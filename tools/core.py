"""Deterministic geospatial math primitives.

These functions are *pure* (numpy in, numpy/scalars out) so they can be unit
tested with synthetic arrays and contain no network or I/O dependencies.

Key Sentinel-2 L2A conventions implemented here:

* **SCL cloud/shadow masking** removes classes 3 (cloud shadow), 8 (cloud
  medium prob.), 9 (cloud high prob.) and 10 (thin cirrus).
* **Processing-baseline >= 04.00 offset correction**: for products processed
  from 2022-01-25 onward, a radiometric offset of 1000 is added to the DN.
  We subtract 1000 *before* scaling by 1e-4 to recover surface reflectance.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Iterable

import numpy as np

# SCL classes that indicate cloud shadow / cloud / cirrus.
SCL_MASK_CLASSES: tuple[int, ...] = (3, 8, 9, 10)

# Baseline 04.00 cutover date (UTC) for the +1000 radiometric offset.
BASELINE_0400_DATE = date(2022, 1, 25)

BOA_OFFSET = 1000
BOA_SCALE = 1e-4


def needs_offset_correction(acquisition: str | date | datetime) -> bool:
    """Return True if the acquisition is on/after the baseline-04.00 cutover."""
    if isinstance(acquisition, datetime):
        d = acquisition.date()
    elif isinstance(acquisition, date):
        d = acquisition
    else:
        d = datetime.fromisoformat(str(acquisition).replace("Z", "+00:00")).date()
    return d >= BASELINE_0400_DATE


def apply_offset_correction(dn: np.ndarray, correct: bool) -> np.ndarray:
    """Convert raw DN to surface reflectance.

    If ``correct`` is True (baseline >= 04.00), subtract the +1000 offset
    before scaling. Returns float reflectance (roughly 0..1).
    """
    dn = dn.astype(np.float64)
    if correct:
        dn = dn - BOA_OFFSET
    return dn * BOA_SCALE


def scl_valid_mask(scl: np.ndarray, mask_classes: Iterable[int] = SCL_MASK_CLASSES) -> np.ndarray:
    """Return a boolean mask that is True for *valid* (non-cloud) pixels."""
    scl = np.asarray(scl)
    invalid = np.isin(scl, list(mask_classes))
    return ~invalid


def valid_pixel_fraction(mask: np.ndarray) -> float:
    """Fraction of True pixels in a boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return 0.0
    return float(mask.sum()) / float(mask.size)


def calculate_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDVI = (NIR - RED) / (NIR + RED), safe against divide-by-zero."""
    red = red.astype(np.float64)
    nir = nir.astype(np.float64)
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(denom == 0, np.nan, (nir - red) / denom)
    return ndvi


def ndvi_statistics(ndvi: np.ndarray, valid_mask: np.ndarray | None = None) -> dict:
    """Compute NDVI summary statistics over valid pixels.

    Parameters
    ----------
    ndvi : 2D array, may contain NaN.
    valid_mask : optional boolean mask of valid (non-cloud) pixels.
    """
    ndvi = np.asarray(ndvi, dtype=np.float64)
    finite = np.isfinite(ndvi)
    if valid_mask is not None:
        finite = finite & np.asarray(valid_mask, dtype=bool)
    vals = ndvi[finite]
    if vals.size == 0:
        raise ValueError("no valid NDVI pixels")
    return {
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "p10": float(np.percentile(vals, 10)),
        "p90": float(np.percentile(vals, 90)),
        "valid_pixel_count": int(vals.size),
    }


def irrigated_area_ha(
    ndvi: np.ndarray,
    pixel_size_m: float,
    ndvi_threshold: float = 0.3,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Area (hectares) of pixels whose NDVI exceeds ``ndvi_threshold``.

    ``pixel_size_m`` is the ground sample distance in metres (10 for S2
    red/NIR). Area is computed from a metric (UTM) pixel size, never degrees.
    """
    ndvi = np.asarray(ndvi, dtype=np.float64)
    green = np.isfinite(ndvi) & (ndvi > ndvi_threshold)
    if valid_mask is not None:
        green = green & np.asarray(valid_mask, dtype=bool)
    pixel_area_ha = (pixel_size_m * pixel_size_m) / 10_000.0
    return float(green.sum()) * pixel_area_ha


def segment_connected_component(
    ndvi: np.ndarray,
    seed_row: int,
    seed_col: int,
    ndvi_threshold: float = 0.3,
) -> np.ndarray:
    """NDVI-threshold segmentation returning the connected component that
    contains the seed pixel. Uses scipy.ndimage labelling (4-connectivity).

    Returns a boolean mask of the component. If the seed itself is below
    threshold, returns an all-False mask.
    """
    from scipy import ndimage

    ndvi = np.asarray(ndvi, dtype=np.float64)
    green = np.isfinite(ndvi) & (ndvi > ndvi_threshold)
    if not green[seed_row, seed_col]:
        return np.zeros_like(green, dtype=bool)
    labels, _ = ndimage.label(green)
    seed_label = labels[seed_row, seed_col]
    return labels == seed_label


def resample_mask_nearest(mask: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Resample a boolean mask to ``out_shape`` by nearest-neighbour.

    Sentinel-2 SCL is 20 m while B04/B08 are 10 m, so an SCL-derived mask read
    over the same ground window is half the height and width of the NDVI array.
    This upsamples (or downsamples) the mask to the NDVI grid without
    interpolation, so cloud flags stay boolean.
    """
    mask = np.asarray(mask, dtype=bool)
    out_h, out_w = out_shape
    in_h, in_w = mask.shape
    if (in_h, in_w) == (out_h, out_w):
        return mask
    row_idx = (np.arange(out_h) * in_h // out_h).clip(0, in_h - 1)
    col_idx = (np.arange(out_w) * in_w // out_w).clip(0, in_w - 1)
    return mask[row_idx][:, col_idx]


def linear_trend_per_year(dates_iso: list[str], values: list[float]) -> float | None:
    """Least-squares slope of ``values`` vs time, expressed per year.

    Returns None if fewer than two points.
    """
    if len(dates_iso) < 2:
        return None
    t = np.array(
        [datetime.fromisoformat(d.replace("Z", "+00:00")).timestamp() for d in dates_iso],
        dtype=np.float64,
    )
    y = np.array(values, dtype=np.float64)
    t_years = (t - t.min()) / (365.25 * 24 * 3600)
    if np.allclose(t_years, t_years[0]):
        return None
    slope = np.polyfit(t_years, y, 1)[0]
    return float(slope)
