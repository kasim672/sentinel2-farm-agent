"""Tool registry: maps tool names to callables and exposes OpenAI/Ollama
compatible tool specifications for function calling.

The LLM is only ever allowed to pick a tool name and arguments; execution and
all numeric results happen in :mod:`tools.tools`.
"""

from __future__ import annotations

from tools import tools

# name -> (callable, json-schema parameters)
TOOL_SPECS = [
    {
        "name": "identify_farm",
        "description": "Resolve a farm by farm_id (from the demo catalogue) or by lon/lat.",
        "parameters": {
            "type": "object",
            "properties": {
                "farm_id": {"type": "string"},
                "lon": {"type": "number"},
                "lat": {"type": "number"},
            },
        },
    },
    {
        "name": "search_satellite_images",
        "description": "Search Sentinel-2 L2A scenes around a point in a date range.",
        "parameters": {
            "type": "object",
            "properties": {
                "lon": {"type": "number"},
                "lat": {"type": "number"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
                "max_cloud_cover": {"type": "number"},
            },
            "required": ["lon", "lat", "start_date", "end_date"],
        },
    },
    {
        "name": "calculate_ndvi_statistics",
        "description": "Mean/median/std NDVI for a farm on the nearest scene to a date.",
        "parameters": {
            "type": "object",
            "properties": {
                "lon": {"type": "number"},
                "lat": {"type": "number"},
                "date": {"type": "string"},
            },
            "required": ["lon", "lat", "date"],
        },
    },
    {
        "name": "calculate_irrigated_area",
        "description": "Irrigated (NDVI>threshold) area in hectares for a farm on a date.",
        "parameters": {
            "type": "object",
            "properties": {
                "lon": {"type": "number"},
                "lat": {"type": "number"},
                "date": {"type": "string"},
                "ndvi_threshold": {"type": "number"},
            },
            "required": ["lon", "lat", "date"],
        },
    },
    {
        "name": "compare_temporal_observations",
        "description": "Compare NDVI and irrigated area between two dates for a farm.",
        "parameters": {
            "type": "object",
            "properties": {
                "lon": {"type": "number"},
                "lat": {"type": "number"},
                "date_a": {"type": "string"},
                "date_b": {"type": "string"},
            },
            "required": ["lon", "lat", "date_a", "date_b"],
        },
    },
    {
        "name": "summarize_farm_history",
        "description": "NDVI time series and multi-year trend for a farm over a range.",
        "parameters": {
            "type": "object",
            "properties": {
                "lon": {"type": "number"},
                "lat": {"type": "number"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
            "required": ["lon", "lat", "start_date", "end_date"],
        },
    },
]

TOOL_FUNCTIONS = {
    "identify_farm": tools.identify_farm,
    "search_satellite_images": tools.search_satellite_images,
    "calculate_ndvi_statistics": tools.calculate_ndvi_statistics,
    "calculate_irrigated_area": tools.calculate_irrigated_area,
    "compare_temporal_observations": tools.compare_temporal_observations,
    "summarize_farm_history": tools.summarize_farm_history,
}


def openai_tool_schema():
    """Return tool specs in OpenAI / Ollama function-calling format."""
    return [{"type": "function", "function": s} for s in TOOL_SPECS]


def call_tool(name: str, arguments: dict):
    if name not in TOOL_FUNCTIONS:
        raise KeyError(f"unknown tool: {name}")
    return TOOL_FUNCTIONS[name](**arguments)
