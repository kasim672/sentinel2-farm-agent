"""Rebuild the farm catalogue data/farm_catalogue/aljawf_candidates_2023.geojson.

Method: one Sentinel-2 L2A scene, NDVI = (B08 - B04) / (B08 + B04), invalid
pixels (SCL 0, 3, 8, 9, 10) set to 0, NDVI threshold, morphological cleanup,
distance-transform watershed to split touching blobs, then area and
circularity filters. Each surviving region becomes one catalogue point (the
mean of its outline vertices in WGS 84). The output is a list of UNREVIEWED
candidates, not ground truth.

Two input modes:
  --source stac  (default) read the scene from Microsoft Planetary Computer.
  --ndvi-npz F   read a precomputed NDVI array (keys: ndvi, transform, crs)
                 instead of using the network.

Run:
  PYTHONPATH=. python scripts/build_farm_catalogue.py --out /tmp/cat.geojson
  PYTHONPATH=. python scripts/build_farm_catalogue.py --ndvi-npz ndvi.npz --out /tmp/cat.geojson
  Add --compare data/farm_catalogue/aljawf_candidates_2023.geojson to check a rebuild.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)  # scikit-image 0.26 renames

SCENE_ID = "S2B_MSIL2A_20230228T075849_R035_T37RDP_20230301T190329"
COLLECTION = "sentinel-2-l2a"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
AOI_BBOX = (38.198, 29.955, 38.302, 30.045)  # min lon, min lat, max lon, max lat
SUPPORTED_BBOX = (37.5, 29.5, 39.0, 30.5)  # must match tools/stac_data.SUPPORTED_BBOX
INVALID_SCL = (0, 3, 8, 9, 10)
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "farm_catalogue" / "aljawf_candidates_2023.geojson"


@dataclass(frozen=True)
class CandidateConfig:
    ndvi_threshold: float = 0.30   # NDVI >= 0.30 marks green vegetation against bare desert
    min_area_px: int = 300         # about 3 ha at 10 m/pixel
    max_area_px: int = 50000       # about 500 ha
    min_circularity: float = 0.55  # 4*pi*area / perimeter^2
    close_radius: int = 1
    min_hole_px: int = 50
    watershed_min_distance: int = 15
    pixel_size_m: float = 10.0


def ndvi_mask(ndvi: np.ndarray, cfg: CandidateConfig) -> np.ndarray:
    arr = np.asarray(ndvi, dtype="float32")
    return np.nan_to_num(arr >= cfg.ndvi_threshold).astype(bool)


def clean_mask(mask: np.ndarray, cfg: CandidateConfig) -> np.ndarray:
    from skimage import morphology

    m = morphology.binary_closing(mask, morphology.disk(cfg.close_radius))
    m = morphology.remove_small_holes(m, area_threshold=cfg.min_hole_px)
    return morphology.remove_small_objects(m, min_size=cfg.min_area_px)


def split_touching(mask: np.ndarray, cfg: CandidateConfig) -> np.ndarray:
    from scipy import ndimage as ndi
    from skimage import segmentation
    from skimage.feature import peak_local_max

    if mask.sum() == 0:
        return np.zeros(mask.shape, dtype="int32")
    distance = ndi.distance_transform_edt(mask)
    coords = peak_local_max(distance, min_distance=cfg.watershed_min_distance, labels=mask)
    seeds = np.zeros(distance.shape, dtype=bool)
    if len(coords):
        seeds[tuple(coords.T)] = True
    markers, _ = ndi.label(seeds)
    if markers.max() == 0:
        labels, _ = ndi.label(mask)
        return labels.astype("int32")
    return segmentation.watershed(-distance, markers, mask=mask).astype("int32")


def circularity(area_px: float, perimeter_px: float) -> float:
    if perimeter_px <= 0:
        return 0.0
    c = 4.0 * math.pi * area_px / (perimeter_px * perimeter_px)
    return float(min(max(c, 0.0), 1.0))


def region_candidates(labels: np.ndarray, cfg: CandidateConfig) -> list[dict]:
    from skimage import measure

    out = []
    for prop in measure.regionprops(labels):
        if prop.area < cfg.min_area_px or prop.area > cfg.max_area_px:
            continue
        circ = circularity(prop.area, prop.perimeter)
        if circ < cfg.min_circularity:
            continue
        out.append({
            "label": int(prop.label),
            "area_px": int(prop.area),
            "area_ha": prop.area * cfg.pixel_size_m ** 2 / 1e4,
            "circularity": round(circ, 4),
        })
    return out


def detect(ndvi: np.ndarray, cfg: CandidateConfig | None = None):
    cfg = cfg or CandidateConfig()
    veg = clean_mask(ndvi_mask(ndvi, cfg), cfg)
    labels = split_touching(veg, cfg)
    return labels, region_candidates(labels, cfg)


def load_ndvi_from_stac(scene_id: str = SCENE_ID):
    """Return (ndvi, transform, crs_string) for one scene over AOI_BBOX."""
    import odc.stac
    import planetary_computer as pc
    import pystac_client

    cat = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    item = next(iter(cat.search(collections=[COLLECTION], ids=[scene_id]).items()), None)
    if item is None:
        raise SystemExit(f"scene {scene_id} not found in {COLLECTION}")
    ds = odc.stac.load([item], bands=["B04", "B08", "SCL"], bbox=list(AOI_BBOX), resolution=10,
                       chunks={"x": 1024, "y": 1024}, groupby="solar_day")
    arr = ds.isel(time=0).compute()
    baseline = float(item.properties.get("s2:processing_baseline", "nan"))
    offset = baseline >= 4.0  # baseline 04.00 and later add +1000 to reflectance DN

    def band(name):
        b = arr[name].values.astype("float32")
        return np.clip(b - 1000, 0, None) if offset else b

    b4, b8, scl = band("B04"), band("B08"), arr["SCL"].values
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    valid = ~np.isin(scl, INVALID_SCL) & np.isfinite(b4) & np.isfinite(b8)
    ndvi = np.where(valid, ndvi, 0.0).astype("float32")
    return ndvi, np.array(ds.odc.geobox.affine).reshape(-1)[:6], str(ds.odc.geobox.crs)


def load_ndvi_from_npz(path: Path):
    z = np.load(path, allow_pickle=False)
    return z["ndvi"], z["transform"], str(z["crs"])


def to_features(labels, cands, transform, crs, scene_id: str) -> list[dict]:
    from affine import Affine
    from pyproj import Transformer
    from shapely.geometry import Polygon
    from skimage import measure

    aff = Affine(*[float(v) for v in transform])
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    feats = []
    for c in cands:
        contours = measure.find_contours((labels == c["label"]).astype(float), 0.5)
        if not contours:
            continue
        cont = max(contours, key=len)
        poly = Polygon([aff * (x, y) for y, x in cont])
        if not poly.is_valid or poly.area <= 0:
            continue
        ring = list(poly.exterior.coords)
        lons, lats = tr.transform([p[0] for p in ring], [p[1] for p in ring])
        lon, lat = float(np.mean(lons)), float(np.mean(lats))
        if not (SUPPORTED_BBOX[0] <= lon <= SUPPORTED_BBOX[2] and SUPPORTED_BBOX[1] <= lat <= SUPPORTED_BBOX[3]):
            continue
        feats.append((c["label"], lon, lat, c))
    feats.sort(key=lambda t: t[0])
    return [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
        "properties": {
            "farm_id": f"aljawf_cand_{cid:03d}",
            "name": f"Al-Jawf candidate {cid}",
            "label_status": "candidate, unreviewed",
            "source": "ndvi_threshold_detector",
            "scene_id": scene_id,
            "area_ha": round(c["area_ha"], 2),
            "circularity": c["circularity"],
        },
    } for cid, lon, lat, c in feats]


def build(ndvi, transform, crs, scene_id: str = SCENE_ID) -> dict:
    labels, cands = detect(ndvi)
    return {
        "type": "FeatureCollection",
        "name": "aljawf_candidates_2023",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "_note": (f"Candidate center-pivot centroids from Sentinel-2 L2A scene {scene_id}, "
                  "NDVI threshold 0.30 detector (scripts/build_farm_catalogue.py). "
                  "UNREVIEWED candidates, not ground truth."),
        "features": to_features(labels, cands, transform, crs, scene_id),
    }


def compare(new: dict, old_path: Path) -> dict:
    """Match features by farm_id; report count, centroid offset and area difference."""
    old = json.loads(old_path.read_text())
    area_keys = ("area_ha", "area_ha_p2")
    def area(f):
        p = f["properties"]
        return next(p[k] for k in area_keys if k in p)
    o = {f["properties"]["farm_id"]: f for f in old["features"]}
    n = {f["properties"]["farm_id"]: f for f in new["features"]}
    common = sorted(set(o) & set(n))
    dpos = [max(abs(o[k]["geometry"]["coordinates"][i] - n[k]["geometry"]["coordinates"][i]) for i in (0, 1))
            for k in common]
    darea = [abs(area(o[k]) - area(n[k])) for k in common]
    return {"count_old": len(o), "count_new": len(n), "common_ids": len(common),
            "only_old": len(set(o) - set(n)), "only_new": len(set(n) - set(o)),
            "max_centroid_diff_deg": max(dpos, default=None),
            "max_area_diff_ha": max(darea, default=None),
            "sum_area_old_ha": round(sum(area(o[k]) for k in o), 2),
            "sum_area_new_ha": round(sum(area(n[k]) for k in n), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ndvi-npz", type=Path, help="read NDVI from this .npz instead of STAC")
    ap.add_argument("--scene-id", default=SCENE_ID)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--compare", type=Path, help="existing catalogue to compare with")
    args = ap.parse_args()
    ndvi, transform, crs = (load_ndvi_from_npz(args.ndvi_npz) if args.ndvi_npz
                            else load_ndvi_from_stac(args.scene_id))
    cat = build(ndvi, transform, crs, args.scene_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cat, indent=1))
    print(f"wrote {args.out}: {len(cat['features'])} candidates")
    if args.compare:
        print(json.dumps(compare(cat, args.compare), indent=1))


if __name__ == "__main__":
    main()
