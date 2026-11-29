"""Sentinel-2 L2A data access via Microsoft Planetary Computer STAC.

Responsibilities:
* search STAC items around a lon/lat within a date range;
* read a small (<= 2 km) window of a scene in its native UTM CRS;
* apply the baseline-04.00 +1000 offset correction;
* read the SCL band and build a valid-pixel mask;
* cache downloaded windows on disk (keyed by item/band/window).

All heavy imports (rasterio, pystac_client, planetary_computer) are local to
functions so the pure-math module and tests can be imported without the geo
stack installed.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"

# Supported demo area: Al Jawf center pivots near 30.00 N, 38.25 E.
SUPPORTED_BBOX = (37.5, 29.5, 39.0, 30.5)  # (min_lon, min_lat, max_lon, max_lat)

CACHE_DIR = Path(
    os.environ.get(
        "S2QA_CACHE_DIR",
        str(Path(__file__).resolve().parent.parent / "data" / "cache"),
    )
)


def point_in_supported_area(lon: float, lat: float) -> bool:
    min_lon, min_lat, max_lon, max_lat = SUPPORTED_BBOX
    return (min_lon <= lon <= max_lon) and (min_lat <= lat <= max_lat)


def _cache_key(*parts: object) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def search_items(
    lon: float,
    lat: float,
    start_date: str,
    end_date: str,
    max_cloud_cover: float = 60.0,
):
    """Return a list of signed STAC items sorted by acquisition datetime."""
    import planetary_computer as pc
    from pystac_client import Client

    catalog = Client.open(STAC_URL, modifier=pc.sign_inplace)
    search = catalog.search(
        collections=[COLLECTION],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    )
    items = list(search.items())
    items.sort(key=lambda it: it.datetime)
    return items


def _utm_window_bounds(lon: float, lat: float, window_km: float, dst_crs):
    """Return a (minx, miny, maxx, maxy) window in the scene's UTM CRS."""
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    cx, cy = transformer.transform(lon, lat)
    half = window_km * 1000.0 / 2.0
    return (cx - half, cy - half, cx + half, cy + half)


def read_window(item, asset_key: str, lon: float, lat: float, window_km: float = 2.0):
    """Read a UTM window of one asset. Returns (array, transform, crs).

    Uses an on-disk .npy cache keyed by item id, asset and window.
    """
    import rasterio
    from rasterio.windows import from_bounds

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(item.id, asset_key, round(lon, 5), round(lat, 5), window_km)
    cache_arr = CACHE_DIR / f"{key}.npy"
    cache_meta = CACHE_DIR / f"{key}.meta.npy"

    href = item.assets[asset_key].href
    with rasterio.open(href) as src:
        bounds = _utm_window_bounds(lon, lat, window_km, src.crs)
        win = from_bounds(*bounds, transform=src.transform)
        if cache_arr.exists() and cache_meta.exists():
            arr = np.load(cache_arr)
        else:
            arr = src.read(1, window=win)
            np.save(cache_arr, arr)
        win_transform = src.window_transform(win)
        crs = src.crs
        if not cache_meta.exists():
            np.save(cache_meta, np.array([crs.to_epsg() or 0]))
    return arr, win_transform, crs


def pixel_size_m(transform) -> float:
    """Ground sample distance (metres) from an affine transform."""
    return abs(transform.a)


def read_scl_window(item, lon: float, lat: float, window_km: float = 2.0):
    """Read just the SCL band over the farm window. Returns the SCL array.

    Used by clear-sky selection so a candidate scene can be scored on its
    valid-pixel fraction before the (larger) red/NIR bands are fetched.
    """
    scl, _, _ = read_window(item, "SCL", lon, lat, window_km)
    return scl


def select_clear_scene(
    items,
    target_date,
    lon: float,
    lat: float,
    window_km: float = 2.0,
    min_valid_fraction: float = 0.8,
):
    """Pick the clearest-in-window scene closest in time to ``target_date``.

    ``items`` is a list of STAC items. They are ordered by absolute date
    distance to ``target_date``; for each, the SCL window valid-pixel fraction
    is computed and the first scene with fraction >= ``min_valid_fraction`` is
    returned. If none clears the bar, the scene with the highest valid fraction
    seen is returned so the caller can still report the best available.

    Returns a dict:
        item, valid_fraction, scenes_considered, met_threshold, candidates
    or ``None`` if ``items`` is empty.

    This avoids holding more than one SCL window in memory at a time.
    """
    from datetime import datetime as _dt

    from tools import core

    if not items:
        return None
    if isinstance(target_date, str):
        target = _dt.strptime(target_date, "%Y-%m-%d").date()
    else:
        target = target_date

    ordered = sorted(
        items,
        key=lambda it: abs((it.datetime.date() - target).days),
    )

    best = None  # (valid_fraction, item)
    considered = 0
    candidates = []
    for it in ordered:
        considered += 1
        try:
            scl = read_scl_window(it, lon, lat, window_km)
        except Exception as exc:  # transient read failure: skip this candidate
            candidates.append({"item_id": it.id, "error": str(exc)})
            continue
        mask = core.scl_valid_mask(scl)
        vf = core.valid_pixel_fraction(mask)
        candidates.append({
            "item_id": it.id,
            "date": it.datetime.date().isoformat(),
            "valid_fraction": round(vf, 4),
        })
        if best is None or vf > best[0]:
            best = (vf, it)
        if vf >= min_valid_fraction:
            return {
                "item": it,
                "valid_fraction": vf,
                "scenes_considered": considered,
                "met_threshold": True,
                "candidates": candidates,
            }

    # no scene met the threshold: return the best available, flagged
    return {
        "item": best[1],
        "valid_fraction": best[0],
        "scenes_considered": considered,
        "met_threshold": False,
        "candidates": candidates,
    }
