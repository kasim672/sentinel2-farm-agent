"""Integration test: hits Microsoft Planetary Computer (network required).

Run explicitly with:  pytest -m integration -s
"""

import pytest

from agent.schemas import CompareResult, NDVIStats, ToolError
from tools import tools

# demo_pivot_01 from the demo catalogue (label_status "demo, unreviewed"). The point is not
# guaranteed to lie inside a vegetated field on every date, so the default scope="farm"
# can return NO_ACTIVE_FARM; the statistics test uses scope="window".
LON, LAT = 38.250, 30.000
DATE_A = "2023-05-15"
DATE_B = "2023-11-15"


@pytest.mark.integration
def test_search_returns_scenes():
    res = tools.search_satellite_images(LON, LAT, "2023-05-01", "2023-06-01", 60.0)
    assert not isinstance(res, ToolError), getattr(res, "message", res)
    assert res.count >= 1


@pytest.mark.integration
def test_ndvi_statistics_two_dates():
    a = tools.calculate_ndvi_statistics(LON, LAT, DATE_A, scope="window")
    b = tools.calculate_ndvi_statistics(LON, LAT, DATE_B, scope="window")
    assert isinstance(a, NDVIStats), getattr(a, "message", a)
    assert isinstance(b, NDVIStats), getattr(b, "message", b)
    assert -1.0 <= a.mean <= 1.0
    assert a.provenance.crs and a.provenance.crs.upper().startswith("EPSG")
    assert a.provenance.valid_pixel_fraction is not None


@pytest.mark.integration
def test_compare_temporal():
    res = tools.compare_temporal_observations(LON, LAT, DATE_A, DATE_B)
    if isinstance(res, ToolError) and res.code == "NO_ACTIVE_FARM":
        pytest.skip("demo point has no vegetated field (NDVI > 0.3) on one of the dates; "
                    "compare_temporal_observations uses scope='farm' only")
    assert isinstance(res, CompareResult), getattr(res, "message", res)
    assert res.provenance_a.stac_item_ids
    assert res.provenance_b.stac_item_ids
