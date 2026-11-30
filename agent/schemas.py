"""Typed pydantic v2 input/output models for the geospatial tools.

Every observation-bearing output carries a :class:`Provenance` block so that
numbers reported by the agent can always be traced back to concrete STAC
items, acquisition datetimes, the valid-pixel fraction and the CRS the
computation was performed in.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
class Provenance(BaseModel):
    """Traceability metadata attached to every observation-derived result."""

    stac_item_ids: list[str] = Field(
        default_factory=list, description="STAC item ids backing this result."
    )
    acquisition_datetimes: list[str] = Field(
        default_factory=list,
        description="ISO acquisition datetimes of the items used.",
    )
    valid_pixel_fraction: Optional[float] = Field(
        default=None,
        description="Fraction of window pixels kept after SCL masking (0..1).",
    )
    crs: Optional[str] = Field(
        default=None, description="CRS the computation was performed in (e.g. EPSG:32637)."
    )
    collection: str = Field(default="sentinel-2-l2a")
    offset_corrected: bool = Field(
        default=False,
        description="True if the >=04.00 baseline -1000 offset was applied.",
    )
    requested_date: Optional[str] = Field(
        default=None,
        description="The date the user asked about (YYYY-MM-DD).",
    )
    actual_date: Optional[str] = Field(
        default=None,
        description="Acquisition date of the scene actually used (YYYY-MM-DD).",
    )
    date_offset_days: Optional[int] = Field(
        default=None,
        description="Signed difference actual_date - requested_date, in days.",
    )
    scenes_considered: Optional[int] = Field(
        default=None,
        description="Number of candidate scenes inspected during clear-sky selection.",
    )
    notes: Optional[str] = None


# --------------------------------------------------------------------------- #
# Structured errors
# --------------------------------------------------------------------------- #
class ToolError(BaseModel):
    """Structured, machine-readable tool error."""

    error: bool = True
    code: str = Field(
        description=(
            "One of: NO_IMAGERY, ALL_CLOUDY, OUT_OF_AREA, INVALID_DATES, "
            "NOT_FOUND, BACKEND_ERROR."
        )
    )
    message: str
    hint: str | None = Field(default=None, description="Optional structured suggestion, e.g. swapped coordinates.")


# --------------------------------------------------------------------------- #
# Geometry / farm models
# --------------------------------------------------------------------------- #
class Point(BaseModel):
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)


class Farm(BaseModel):
    farm_id: str
    lon: float
    lat: float
    name: Optional[str] = None
    label_status: str = Field(default="demo, unreviewed")


# --------------------------------------------------------------------------- #
# Tool inputs
# --------------------------------------------------------------------------- #
class SearchInput(BaseModel):
    lon: float
    lat: float
    start_date: str = Field(description="ISO date YYYY-MM-DD")
    end_date: str = Field(description="ISO date YYYY-MM-DD")
    max_cloud_cover: float = Field(default=60.0, ge=0, le=100)


class GetImageInput(BaseModel):
    item_id: str
    lon: float
    lat: float
    window_km: float = Field(default=2.0, gt=0, le=2.0)


class NDVIStatsInput(BaseModel):
    lon: float
    lat: float
    date: str
    window_km: float = Field(default=2.0, gt=0, le=2.0)
    max_cloud_cover: float = Field(default=60.0, ge=0, le=100)


class IdentifyFarmInput(BaseModel):
    farm_id: Optional[str] = None
    lon: Optional[float] = None
    lat: Optional[float] = None


class SegmentFarmInput(BaseModel):
    lon: float
    lat: float
    date: str
    ndvi_threshold: float = Field(default=0.3)
    window_km: float = Field(default=2.0, gt=0, le=2.0)


class CompareInput(BaseModel):
    lon: float
    lat: float
    date_a: str
    date_b: str
    window_km: float = Field(default=2.0, gt=0, le=2.0)


class HistoryInput(BaseModel):
    lon: float
    lat: float
    start_date: str
    end_date: str
    window_km: float = Field(default=2.0, gt=0, le=2.0)


# --------------------------------------------------------------------------- #
# Tool outputs
# --------------------------------------------------------------------------- #
class SceneRef(BaseModel):
    item_id: str
    datetime: str
    cloud_cover: Optional[float] = None


class SearchResult(BaseModel):
    scenes: list[SceneRef]
    count: int


class NDVIStats(BaseModel):
    mean: float
    median: float
    std: float
    min: float
    max: float
    p10: float
    p90: float
    valid_pixel_count: int
    scope: str = "farm"  # 'farm' = connected vegetated component at the point; 'window' = whole window
    provenance: Provenance


class AreaResult(BaseModel):
    irrigated_area_ha: float
    total_window_area_ha: float
    ndvi_threshold: float
    provenance: Provenance


class CompareResult(BaseModel):
    ndvi_mean_a: float
    ndvi_mean_b: float
    delta_mean: float
    irrigated_area_ha_a: float
    irrigated_area_ha_b: float
    delta_area_ha: float
    provenance_a: Provenance
    provenance_b: Provenance


class HistoryPoint(BaseModel):
    date: str
    ndvi_mean: float
    valid_pixel_fraction: float
    item_id: str


class HistoryResult(BaseModel):
    series: list[HistoryPoint]
    trend_slope_per_year: Optional[float] = None
    notes: Optional[str] = None
