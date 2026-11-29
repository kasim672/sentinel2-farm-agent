"""Unit tests for deterministic geospatial math (synthetic arrays, no network)."""

import numpy as np
import pytest

from tools import core


def test_ndvi_basic():
    red = np.array([[0.1, 0.2], [0.0, 0.5]])
    nir = np.array([[0.3, 0.2], [0.4, 0.5]])
    ndvi = core.calculate_ndvi(red, nir)
    # (0.3-0.1)/(0.3+0.1) = 0.5
    assert np.isclose(ndvi[0, 0], 0.5)
    # equal -> 0
    assert np.isclose(ndvi[0, 1], 0.0)
    assert np.isclose(ndvi[1, 1], 0.0)


def test_ndvi_divide_by_zero_is_nan():
    red = np.array([[0.0]])
    nir = np.array([[0.0]])
    ndvi = core.calculate_ndvi(red, nir)
    assert np.isnan(ndvi[0, 0])


def test_scl_mask_removes_cloud_classes():
    scl = np.array([[4, 3], [8, 9], [10, 5]])
    mask = core.scl_valid_mask(scl)
    expected = np.array([[True, False], [False, False], [False, True]])
    assert np.array_equal(mask, expected)
    assert np.isclose(core.valid_pixel_fraction(mask), 2 / 6)


def test_offset_correction_applied():
    dn = np.array([[2000.0]])
    # baseline >= 04.00: subtract 1000 then scale 1e-4 -> 0.1
    corrected = core.apply_offset_correction(dn, True)
    assert np.isclose(corrected[0, 0], 0.1)
    # no correction: 2000 * 1e-4 = 0.2
    uncorrected = core.apply_offset_correction(dn, False)
    assert np.isclose(uncorrected[0, 0], 0.2)


def test_needs_offset_correction_date_cutover():
    assert core.needs_offset_correction("2022-02-01") is True
    assert core.needs_offset_correction("2022-01-25") is True
    assert core.needs_offset_correction("2021-12-31") is False


def test_irrigated_area_ha():
    # 4 pixels above threshold, 10 m pixels -> each 0.01 ha -> 0.04 ha
    ndvi = np.array([[0.8, 0.8], [0.8, 0.8], [0.1, 0.1]])
    area = core.irrigated_area_ha(ndvi, pixel_size_m=10.0, ndvi_threshold=0.3)
    assert np.isclose(area, 0.04)


def test_irrigated_area_respects_valid_mask():
    ndvi = np.array([[0.8, 0.8]])
    valid = np.array([[True, False]])
    area = core.irrigated_area_ha(ndvi, 10.0, 0.3, valid)
    assert np.isclose(area, 0.01)


def test_ndvi_statistics():
    ndvi = np.array([[0.2, 0.4], [0.6, np.nan]])
    stats = core.ndvi_statistics(ndvi)
    assert stats["valid_pixel_count"] == 3
    assert np.isclose(stats["mean"], 0.4)
    assert np.isclose(stats["min"], 0.2)
    assert np.isclose(stats["max"], 0.6)


def test_ndvi_statistics_all_invalid_raises():
    ndvi = np.array([[np.nan, np.nan]])
    with pytest.raises(ValueError):
        core.ndvi_statistics(ndvi)


def test_segment_connected_component():
    ndvi = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.8, 0.8, 0.0],
            [0.0, 0.8, 0.8, 0.0],
            [0.0, 0.0, 0.0, 0.9],
        ]
    )
    mask = core.segment_connected_component(ndvi, 1, 1, 0.3)
    # the central 2x2 block only, not the isolated [3,3] pixel
    assert mask.sum() == 4
    assert not mask[3, 3]


def test_segment_seed_below_threshold_empty():
    ndvi = np.array([[0.1, 0.1], [0.1, 0.1]])
    mask = core.segment_connected_component(ndvi, 0, 0, 0.3)
    assert mask.sum() == 0


def test_linear_trend_per_year():
    dates = ["2020-01-01", "2021-01-01", "2022-01-01"]
    values = [0.2, 0.3, 0.4]
    slope = core.linear_trend_per_year(dates, values)
    # ~0.1 NDVI per year
    assert slope is not None
    assert np.isclose(slope, 0.1, atol=0.01)


def test_linear_trend_single_point_none():
    assert core.linear_trend_per_year(["2020-01-01"], [0.2]) is None
