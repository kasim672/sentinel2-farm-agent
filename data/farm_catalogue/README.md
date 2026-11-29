# Farm catalogues

Point catalogues that the agent resolves `farm_id` against (`tools.identify_farm`). `tools/tools.py` defines the default demo catalogue (`configs/farm_catalogue.geojson`) and the candidate catalogue in this directory.

## `aljawf_candidates_2023.geojson`

175 candidate center-pivot centroids in the Al Jawf region, Saudi Arabia. Label status: `candidate, unreviewed`. No candidate has been checked against imagery or field data, and the file is not ground truth.

| Item | Value |
|---|---|
| Scene | Sentinel-2 L2A `S2B_MSIL2A_20230228T075849_R035_T37RDP_20230301T190329` (Planetary Computer, collection `sentinel-2-l2a`, acquired 2023-02-28, processing baseline 05.09) |
| Area read | longitude 38.198 to 38.302 E, latitude 29.955 to 30.045 N, 1005 x 1010 pixels at 10 m (UTM zone 37N) |
| Index | NDVI = (B08 - B04) / (B08 + B04), after the baseline offset correction (-1000 DN) |
| Invalid pixels | SCL classes 0, 3, 8, 9, 10 set to NDVI 0 |
| Vegetation mask | NDVI >= 0.30 |
| Cleanup | binary closing with a disk of radius 1 px, filling of holes up to 50 px, removal of objects under 300 px |
| Splitting | watershed on the distance transform, seeds at local maxima at least 15 px apart |
| Filters | area 300 to 50000 px (3 to 500 ha); circularity 4*pi*A/P^2 of at least 0.55 |
| Output | one point per region: mean of the outline vertices in WGS 84, kept if inside 37.5 to 39.0 E and 29.5 to 30.5 N |
| Properties | `farm_id` (`aljawf_cand_NNN`, NNN is the watershed label), `name`, `label_status`, `source`, `scene_id`, `area_ha`, `circularity` |

The 175 regions cover 3119.3 ha in total. `area_ha` and `circularity` describe the detected region at that date. They are not field boundaries, and touching fields can be merged.

The thresholds are assumptions chosen for green center pivots against bare desert. They have not been calibrated against reviewed labels.

### Rebuild

```bash
# from Planetary Computer (network, about 13 s)
PYTHONPATH=. python scripts/build_farm_catalogue.py --out /tmp/catalogue.geojson \
    --compare data/farm_catalogue/aljawf_candidates_2023.geojson

# from a saved NDVI array (no network; file keys: ndvi, transform, crs)
PYTHONPATH=. python scripts/build_farm_catalogue.py --ndvi-npz ndvi.npz --out /tmp/catalogue.geojson
```

Both modes were run on 2026-11-30. Each produced 175 candidates with the same identifiers, the same centroids (maximum difference 0.0 degrees) and the same areas (maximum difference 0.0 ha) as the committed file.

## `configs/farm_catalogue.geojson` (demo)

Five hand-placed demo points near 30.00 N, 38.25 E, also `demo, unreviewed`. They are used by the integration tests and the Gradio interface. The first point (38.25 E, 30.00 N) has no vegetated field on 2023-05-15 and 2023-11-15, so farm-scope statistics there return `NO_ACTIVE_FARM`.
