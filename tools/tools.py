"""High-level geospatial tools.

Each tool returns a typed pydantic model (with a :class:`Provenance` block) on
success, or a :class:`ToolError` on a recognised failure. The LLM agent only
selects tools and arguments; all numbers originate here.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from agent.schemas import (
    AreaResult,
    CompareResult,
    Farm,
    HistoryPoint,
    HistoryResult,
    NDVIStats,
    Provenance,
    SceneRef,
    SearchResult,
    ToolError,
)
from tools import core, stac_data

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
DEMO_CATALOGUE = CONFIG_DIR / "farm_catalogue.geojson"
CANDIDATE_CATALOGUE = Path(__file__).resolve().parent.parent / "data" / "farm_catalogue" / "aljawf_candidates_2023.geojson"

RED_ASSET = "B04"
NIR_ASSET = "B08"
SCL_ASSET = "SCL"

# Clear-sky-aware scene selection: search this many days each side of the
# requested date, and require at least this valid-pixel fraction over the farm
# window. See docs/architecture.md (provenance model).
SELECTION_PAD_DAYS = 15
MIN_VALID_FRACTION = 0.8


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _valid_date(d: str) -> bool:
    try:
        datetime.strptime(d, "%Y-%m-%d")
        return True
    except (ValueError, TypeError):
        return False


def _day_range(date_str: str, pad: int = SELECTION_PAD_DAYS) -> tuple[str, str]:
    """A +/- ``pad`` day window around a target date for scene selection."""
    from datetime import timedelta

    d = datetime.strptime(date_str, "%Y-%m-%d")
    s = (d - timedelta(days=pad)).strftime("%Y-%m-%d")
    e = (d + timedelta(days=pad)).strftime("%Y-%m-%d")
    return s, e


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
def search_satellite_images(lon, lat, start_date, end_date, max_cloud_cover=60.0):
    if not (_valid_date(start_date) and _valid_date(end_date)):
        return ToolError(code="INVALID_DATES", message="Dates must be YYYY-MM-DD.")
    if start_date > end_date:
        return ToolError(code="INVALID_DATES", message="start_date after end_date.")
    if not stac_data.point_in_supported_area(lon, lat):
        return ToolError(code="OUT_OF_AREA", message="Point outside supported demo area.")
    items = stac_data.search_items(lon, lat, start_date, end_date, max_cloud_cover)
    if not items:
        return ToolError(code="NO_IMAGERY", message="No imagery in range.")
    scenes = [
        SceneRef(
            item_id=it.id,
            datetime=it.datetime.isoformat(),
            cloud_cover=it.properties.get("eo:cloud_cover"),
        )
        for it in items
    ]
    return SearchResult(scenes=scenes, count=len(scenes))


def _load_bands(item, lon, lat, window_km):
    """Load red, nir, scl for an item window; apply offset; build valid mask."""
    red_dn, transform, crs = stac_data.read_window(item, RED_ASSET, lon, lat, window_km)
    nir_dn, _, _ = stac_data.read_window(item, NIR_ASSET, lon, lat, window_km)
    scl, _, _ = stac_data.read_window(item, SCL_ASSET, lon, lat, window_km)

    correct = core.needs_offset_correction(item.datetime)
    red = core.apply_offset_correction(red_dn, correct)
    nir = core.apply_offset_correction(nir_dn, correct)
    valid = core.scl_valid_mask(scl)
    # SCL is 20 m while B04/B08 are 10 m: upsample the mask to the NDVI grid so
    # the boolean mask broadcasts against red/nir (nearest-neighbour, no interp).
    if valid.shape != red.shape:
        valid = core.resample_mask_nearest(valid, red.shape)
    return red, nir, valid, transform, crs, correct


def get_satellite_image(lon, lat, date, window_km=2.0, max_cloud_cover=60.0,
                        min_valid_fraction=MIN_VALID_FRACTION):
    """Resolve the clearest in-window scene near ``date`` and return band
    arrays + metadata.

    Scene selection: search +/- ``SELECTION_PAD_DAYS`` days,
    then among the candidates, in order of date distance, take the closest
    scene whose valid-pixel fraction over the farm window is at least
    ``min_valid_fraction``. If none clears the bar, the best-available scene is
    used and ``met_threshold`` is False so the caller can report ALL_CLOUDY.

    Returns a dict (not a pydantic model) for internal reuse, or ToolError.
    """
    if not _valid_date(date):
        return ToolError(code="INVALID_DATES", message="Date must be YYYY-MM-DD.")
    if not stac_data.point_in_supported_area(lon, lat):
        return ToolError(code="OUT_OF_AREA", message="Point outside supported demo area.")
    s, e = _day_range(date)
    items = stac_data.search_items(lon, lat, s, e, max_cloud_cover)
    if not items:
        return ToolError(code="NO_IMAGERY", message=f"No imagery near {date}.")

    sel = stac_data.select_clear_scene(
        items, date, lon, lat, window_km, min_valid_fraction
    )
    if sel is None:
        return ToolError(code="NO_IMAGERY", message=f"No imagery near {date}.")
    item = sel["item"]

    red, nir, valid, transform, crs, correct = _load_bands(item, lon, lat, window_km)

    requested = datetime.strptime(date, "%Y-%m-%d").date()
    actual = item.datetime.date()
    return {
        "item": item,
        "red": red,
        "nir": nir,
        "valid": valid,
        "transform": transform,
        "crs": crs,
        "offset_corrected": correct,
        "requested_date": date,
        "actual_date": actual.isoformat(),
        "date_offset_days": (actual - requested).days,
        "selection_valid_fraction": sel["valid_fraction"],
        "scenes_considered": sel["scenes_considered"],
        "met_threshold": sel["met_threshold"],
    }


def _provenance_from_scene(scene, valid_fraction=None):
    """Build a Provenance block from a get_satellite_image() scene dict."""
    return Provenance(
        stac_item_ids=[scene["item"].id],
        acquisition_datetimes=[scene["item"].datetime.isoformat()],
        valid_pixel_fraction=(
            valid_fraction if valid_fraction is not None
            else scene.get("selection_valid_fraction")
        ),
        crs=str(scene["crs"]),
        offset_corrected=scene["offset_corrected"],
        requested_date=scene.get("requested_date"),
        actual_date=scene.get("actual_date"),
        date_offset_days=scene.get("date_offset_days"),
        scenes_considered=scene.get("scenes_considered"),
    )


def filter_cloudy_pixels(scl: np.ndarray):
    """Return (valid_mask, valid_fraction) from an SCL array."""
    mask = core.scl_valid_mask(scl)
    return mask, core.valid_pixel_fraction(mask)


def calculate_ndvi(red: np.ndarray, nir: np.ndarray):
    return core.calculate_ndvi(red, nir)


MIN_FARM_PIXELS = 100  # 1 ha at 10 m


def calculate_ndvi_statistics(lon, lat, date, window_km=2.0, max_cloud_cover=60.0,
                              scope="farm", ndvi_threshold=0.3):
    """NDVI statistics. scope='farm' (default): only pixels of the connected
    vegetated component containing the point. scope='window': every valid pixel
    in the window (labelled as such in the result)."""
    scene = get_satellite_image(lon, lat, date, window_km, max_cloud_cover)
    if isinstance(scene, ToolError):
        return scene
    vf = core.valid_pixel_fraction(scene["valid"])
    if vf == 0.0:
        return ToolError(code="ALL_CLOUDY", message="All pixels cloudy/shadowed.")
    if not scene["met_threshold"]:
        return ToolError(
            code="ALL_CLOUDY",
            message=(
                f"No scene within +/-{SELECTION_PAD_DAYS} days reached valid "
                f"fraction {MIN_VALID_FRACTION:.2f}; best was "
                f"{scene['selection_valid_fraction']:.2f} over "
                f"{scene['scenes_considered']} scenes."
            ),
        )
    ndvi = core.calculate_ndvi(scene["red"], scene["nir"])
    use = scene["valid"]
    if scope == "farm":
        r, c = ndvi.shape[0] // 2, ndvi.shape[1] // 2
        comp = DEFAULT_SEGMENTER.segment(np.where(use, ndvi, -1.0), r, c, ndvi_threshold)
        comp = np.asarray(comp, dtype=bool) & use
        if int(comp.sum()) < MIN_FARM_PIXELS:
            return ToolError(
                code="NO_ACTIVE_FARM",
                message=(f"No vegetated field (NDVI > {ndvi_threshold}, >= {MIN_FARM_PIXELS} px) "
                         "contains the point on this date; use scope='window' for window statistics."),
            )
        use = comp
    elif scope != "window":
        return ToolError(code="INVALID_ARGUMENT", message="scope must be 'farm' or 'window'.")
    try:
        stats = core.ndvi_statistics(ndvi, use)
    except ValueError:
        return ToolError(code="ALL_CLOUDY", message="No valid NDVI pixels.")
    prov = _provenance_from_scene(scene, valid_fraction=vf)
    return NDVIStats(**stats, scope=scope, provenance=prov)


def identify_farm(farm_id=None, lon=None, lat=None):
    if farm_id is not None:
        cats = [c for c in (CANDIDATE_CATALOGUE, DEMO_CATALOGUE) if c.exists()]
        if not cats:
            return ToolError(code="NOT_FOUND", message="Farm catalogue missing.")
        feats = [f for c in cats for f in json.loads(c.read_text())["features"]]
        for feat in feats:
            if feat["properties"].get("farm_id") == farm_id:
                lon_, lat_ = feat["geometry"]["coordinates"]
                return Farm(
                    farm_id=farm_id,
                    lon=lon_,
                    lat=lat_,
                    name=feat["properties"].get("name"),
                    label_status=feat["properties"].get("label_status", "demo, unreviewed"),
                )
        return ToolError(code="NOT_FOUND", message=f"farm_id {farm_id} not in catalogue.")
    if lon is not None and lat is not None:
        if not stac_data.point_in_supported_area(lon, lat):
            if stac_data.point_in_supported_area(lat, lon):
                return ToolError(
                    code="OUT_OF_AREA",
                    message="Point outside supported area.",
                    hint=(f"SWAPPED_COORDINATES: lon={lon} lat={lat} is outside the area, but "
                          f"lon={lat} lat={lon} is inside. lon is the east-west value, lat the "
                          f"north-south value. Retry with lon={lat}, lat={lon} if that is intended."),
                )
            return ToolError(code="OUT_OF_AREA", message="Point outside supported area.")
        return Farm(farm_id=f"adhoc_{lon:.4f}_{lat:.4f}", lon=lon, lat=lat,
                    label_status="adhoc, unreviewed")
    return ToolError(code="NOT_FOUND", message="Provide farm_id or lon/lat.")


class Segmenter:
    """Pluggable segmentation interface (a trained segmentation model can replace the NDVI threshold)."""

    def segment(self, ndvi, seed_row, seed_col, ndvi_threshold=0.3):
        raise NotImplementedError


class NDVIThresholdSegmenter(Segmenter):
    def segment(self, ndvi, seed_row, seed_col, ndvi_threshold=0.3):
        return core.segment_connected_component(ndvi, seed_row, seed_col, ndvi_threshold)


DEFAULT_SEGMENTER: Segmenter = NDVIThresholdSegmenter()


def segment_farm(lon, lat, date, ndvi_threshold=0.3, window_km=2.0,
                 segmenter: Segmenter | None = None):
    scene = get_satellite_image(lon, lat, date, window_km)
    if isinstance(scene, ToolError):
        return scene
    ndvi = core.calculate_ndvi(scene["red"], scene["nir"])
    seg = segmenter or DEFAULT_SEGMENTER
    r, c = ndvi.shape[0] // 2, ndvi.shape[1] // 2  # point at window centre
    mask = seg.segment(ndvi, r, c, ndvi_threshold)
    px = stac_data.pixel_size_m(scene["transform"])
    area_ha = float(mask.sum()) * (px * px) / 10_000.0
    prov = _provenance_from_scene(
        scene, valid_fraction=core.valid_pixel_fraction(scene["valid"])
    )
    return {"mask": mask, "area_ha": area_ha, "provenance": prov}


def calculate_irrigated_area(lon, lat, date, ndvi_threshold=0.3, window_km=2.0):
    scene = get_satellite_image(lon, lat, date, window_km)
    if isinstance(scene, ToolError):
        return scene
    vf = core.valid_pixel_fraction(scene["valid"])
    if vf == 0.0:
        return ToolError(code="ALL_CLOUDY", message="All pixels cloudy/shadowed.")
    if not scene["met_threshold"]:
        return ToolError(
            code="ALL_CLOUDY",
            message=(
                f"No scene within +/-{SELECTION_PAD_DAYS} days reached valid "
                f"fraction {MIN_VALID_FRACTION:.2f}; best was "
                f"{scene['selection_valid_fraction']:.2f}."
            ),
        )
    ndvi = core.calculate_ndvi(scene["red"], scene["nir"])
    px = stac_data.pixel_size_m(scene["transform"])
    area = core.irrigated_area_ha(ndvi, px, ndvi_threshold, scene["valid"])
    total = (ndvi.size * px * px) / 10_000.0
    prov = _provenance_from_scene(scene, valid_fraction=vf)
    return AreaResult(
        irrigated_area_ha=area,
        total_window_area_ha=total,
        ndvi_threshold=ndvi_threshold,
        provenance=prov,
    )


def compare_temporal_observations(lon, lat, date_a, date_b, window_km=2.0,
                                  ndvi_threshold=0.3):
    a = calculate_ndvi_statistics(lon, lat, date_a, window_km)
    if isinstance(a, ToolError):
        return a
    b = calculate_ndvi_statistics(lon, lat, date_b, window_km)
    if isinstance(b, ToolError):
        return b
    area_a = calculate_irrigated_area(lon, lat, date_a, ndvi_threshold, window_km)
    area_b = calculate_irrigated_area(lon, lat, date_b, ndvi_threshold, window_km)
    if isinstance(area_a, ToolError):
        return area_a
    if isinstance(area_b, ToolError):
        return area_b
    return CompareResult(
        ndvi_mean_a=a.mean,
        ndvi_mean_b=b.mean,
        delta_mean=b.mean - a.mean,
        irrigated_area_ha_a=area_a.irrigated_area_ha,
        irrigated_area_ha_b=area_b.irrigated_area_ha,
        delta_area_ha=area_b.irrigated_area_ha - area_a.irrigated_area_ha,
        provenance_a=a.provenance,
        provenance_b=b.provenance,
    )


def generate_change_map(lon, lat, date_a, date_b, window_km=2.0, out_path=None):
    """Compute per-pixel NDVI difference (B - A) and optionally save a PNG."""
    sa = get_satellite_image(lon, lat, date_a, window_km)
    if isinstance(sa, ToolError):
        return sa
    sb = get_satellite_image(lon, lat, date_b, window_km)
    if isinstance(sb, ToolError):
        return sb
    ndvi_a = core.calculate_ndvi(sa["red"], sa["nir"])
    ndvi_b = core.calculate_ndvi(sb["red"], sb["nir"])
    h = min(ndvi_a.shape[0], ndvi_b.shape[0])
    w = min(ndvi_a.shape[1], ndvi_b.shape[1])
    diff = ndvi_b[:h, :w] - ndvi_a[:h, :w]
    saved = None
    if out_path:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.figure(figsize=(5, 5))
            plt.imshow(diff, cmap="RdYlGn", vmin=-0.5, vmax=0.5)
            plt.colorbar(label="ΔNDVI")
            plt.title(f"NDVI change {date_a} → {date_b}")
            plt.tight_layout()
            plt.savefig(out_path, dpi=100)
            plt.close()
            saved = out_path
        except Exception as exc:  # pragma: no cover - plotting optional
            saved = f"ERROR:{exc}"
    return {
        "delta_ndvi_mean": float(np.nanmean(diff)),
        "map_path": saved,
        "item_a": sa["item"].id,
        "item_b": sb["item"].id,
    }


HISTORY_MIN_VALID_FRACTION = 0.8
HISTORY_MAX_CANDIDATES_PER_MONTH = 3


def _item_cloud_cover(item) -> float:
    value = (getattr(item, "properties", None) or {}).get("eo:cloud_cover")
    return float(value) if value is not None else 100.0


def select_monthly_scenes(items, window_valid_fraction,
                          min_valid_fraction=HISTORY_MIN_VALID_FRACTION,
                          max_candidates=HISTORY_MAX_CANDIDATES_PER_MONTH):
    """Pick at most one scene per calendar month for the history tool.

    Within each month (by acquisition date) the scenes are ordered by scene
    cloud cover (``eo:cloud_cover``, ascending; ties by date). At most
    ``max_candidates`` scenes are tested per month with
    ``window_valid_fraction(item)``, the valid-pixel fraction of the farm
    window from the SCL band. The first scene with a fraction of at least
    ``min_valid_fraction`` is chosen. A month with no such scene is skipped and
    reported. ``window_valid_fraction`` may return None for a failed read.

    Returns ``(selected, skipped_months, scl_reads)``; ``selected`` is a list of
    ``(item, valid_fraction)`` ordered by date.
    """
    by_month: dict[str, list] = {}
    for it in items:
        by_month.setdefault(it.datetime.strftime("%Y-%m"), []).append(it)
    selected, skipped, reads = [], [], 0
    for month in sorted(by_month):
        ordered = sorted(by_month[month], key=lambda it: (_item_cloud_cover(it), it.datetime))
        chosen = None
        for it in ordered[:max_candidates]:
            reads += 1
            vf = window_valid_fraction(it)
            if vf is not None and vf >= min_valid_fraction:
                chosen = (it, vf)
                break
        if chosen is None:
            skipped.append(month)
        else:
            selected.append(chosen)
    selected.sort(key=lambda pair: pair[0].datetime)
    return selected, skipped, reads


def _scl_valid_fraction(item, lon, lat, window_km):
    try:
        scl = stac_data.read_scl_window(item, lon, lat, window_km)
    except Exception:
        return None
    return core.valid_pixel_fraction(core.scl_valid_mask(scl))


def summarize_farm_history(lon, lat, start_date, end_date, window_km=2.0,
                           max_cloud_cover=40.0):
    """NDVI series and trend using at most one scene per calendar month.

    Sampling rule: see ``select_monthly_scenes`` and docs/evaluation.md. The
    red and NIR windows are read only for the selected scene of each month.
    """
    if not (_valid_date(start_date) and _valid_date(end_date)):
        return ToolError(code="INVALID_DATES", message="Dates must be YYYY-MM-DD.")
    if not stac_data.point_in_supported_area(lon, lat):
        return ToolError(code="OUT_OF_AREA", message="Point outside supported area.")
    items = stac_data.search_items(lon, lat, start_date, end_date, max_cloud_cover)
    if not items:
        return ToolError(code="NO_IMAGERY", message="No imagery in range.")
    selected, skipped, _ = select_monthly_scenes(
        items, lambda it: _scl_valid_fraction(it, lon, lat, window_km))
    series = []
    for it, _vf in selected:
        try:
            red, nir, valid, transform, crs, correct = _load_bands(it, lon, lat, window_km)
        except Exception:
            continue
        vf = core.valid_pixel_fraction(valid)
        if vf < HISTORY_MIN_VALID_FRACTION:
            continue
        ndvi = core.calculate_ndvi(red, nir)
        try:
            stats = core.ndvi_statistics(ndvi, valid)
        except ValueError:
            continue
        series.append(
            HistoryPoint(
                date=it.datetime.date().isoformat(),
                ndvi_mean=stats["mean"],
                valid_pixel_fraction=vf,
                item_id=it.id,
            )
        )
    if not series:
        return ToolError(code="ALL_CLOUDY", message="No sufficiently clear scenes.")
    slope = core.linear_trend_per_year([p.date for p in series], [p.ndvi_mean for p in series])
    months = len({p.date[:7] for p in series})
    notes = (f"Sampling: one scene per calendar month, lowest scene cloud cover with "
             f"window valid fraction >= {HISTORY_MIN_VALID_FRACTION}, at most "
             f"{HISTORY_MAX_CANDIDATES_PER_MONTH} candidates tested per month. "
             f"{len(items)} scenes found, {len(series)} used in {months} months, "
             f"{len(skipped)} months skipped.")
    return HistoryResult(series=series, trend_slope_per_year=slope, notes=notes)
