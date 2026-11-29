"""Tool-level tests: structured errors, catalogue lookup, pluggable segmenter.

These avoid the network by testing validation paths and pure-input tools.
"""

import numpy as np

from agent.schemas import Farm, ToolError
from tools import tools


def test_invalid_dates_error():
    err = tools.search_satellite_images(38.25, 30.0, "not-a-date", "2023-01-01")
    assert isinstance(err, ToolError)
    assert err.code == "INVALID_DATES"


def test_start_after_end_error():
    err = tools.search_satellite_images(38.25, 30.0, "2023-02-01", "2023-01-01")
    assert isinstance(err, ToolError)
    assert err.code == "INVALID_DATES"


def test_out_of_area_error():
    err = tools.search_satellite_images(0.0, 0.0, "2023-01-01", "2023-02-01")
    assert isinstance(err, ToolError)
    assert err.code == "OUT_OF_AREA"


def test_identify_farm_by_id():
    f = tools.identify_farm(farm_id="demo_pivot_01")
    assert isinstance(f, Farm)
    assert np.isclose(f.lon, 38.250)
    assert np.isclose(f.lat, 30.000)
    assert "demo" in f.label_status
    c = tools.identify_farm(farm_id="aljawf_cand_001")
    assert isinstance(c, Farm) and "candidate" in c.label_status


def test_identify_farm_unknown_id():
    err = tools.identify_farm(farm_id="nope")
    assert isinstance(err, ToolError)
    assert err.code == "NOT_FOUND"


def test_identify_farm_by_coords_out_of_area():
    err = tools.identify_farm(lon=0.0, lat=0.0)
    assert isinstance(err, ToolError)
    assert err.code == "OUT_OF_AREA"


def test_identify_farm_by_coords_in_area():
    f = tools.identify_farm(lon=38.25, lat=30.0)
    assert isinstance(f, Farm)
    assert "unreviewed" in f.label_status


def test_pluggable_segmenter_interface():
    ndvi = np.array([[0.8, 0.8], [0.8, 0.8]])

    class FullSegmenter(tools.Segmenter):
        def segment(self, ndvi, r, c, ndvi_threshold=0.3):
            return np.ones_like(ndvi, dtype=bool)

    seg = FullSegmenter()
    mask = seg.segment(ndvi, 0, 0)
    assert mask.all()


def test_farm_scope_excludes_bare_soil(monkeypatch):
    """Regression: farm stats must not average the whole window (bare soil)."""
    import numpy as np
    from tools import tools as T
    n = 120
    red = np.full((n, n), 0.30); nir = np.full((n, n), 0.33)  # bare soil, NDVI ~0.05
    red[40:80, 40:80] = 0.05; nir[40:80, 40:80] = 0.45          # field, NDVI ~0.8
    scene = {"red": red, "nir": nir, "valid": np.ones((n, n), bool), "met_threshold": True,
             "selection_valid_fraction": 1.0, "scenes_considered": 1}
    monkeypatch.setattr(T, "get_satellite_image", lambda *a, **k: scene)
    monkeypatch.setattr(T, "_provenance_from_scene", lambda s, valid_fraction=None: __import__("agent.schemas", fromlist=["Provenance"]).Provenance.model_construct())
    farm = T.calculate_ndvi_statistics(0, 0, "2023-05-15", scope="farm")
    win = T.calculate_ndvi_statistics(0, 0, "2023-05-15", scope="window")
    assert farm.scope == "farm" and farm.mean > 0.7 and farm.valid_pixel_count == 1600
    assert win.scope == "window" and win.mean < 0.3
    scene["red"] = np.full((n, n), 0.30); scene["nir"] = np.full((n, n), 0.33)
    err = T.calculate_ndvi_statistics(0, 0, "2023-05-15", scope="farm")
    assert err.code == "NO_ACTIVE_FARM"
