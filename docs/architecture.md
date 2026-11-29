# Architecture

```mermaid
flowchart LR
  U[User question] --> L[LLM via Ollama\nqwen2.5:3b, temperature 0]
  L -->|tool name + JSON args| R[registry.call_tool\npydantic validation]
  R --> T[Deterministic tools\ntools/tools.py]
  T --> S[STAC search + signing\nPlanetary Computer]
  T --> C[core.py pure math\nSCL mask, NDVI, area]
  T -->|typed result + Provenance or ToolError| L
  L -->|draft answer| V[Numeric grounding verifier\nagent/verifier.py]
  V -->|all numbers supported| A[Answer + provenance]
  V -->|unsupported numbers| W[One rewrite request] --> L
```

## Control loop (`agent/loop.py`)
1. System prompt + question go to the LLM with the tool JSON schemas.
2. If the LLM returns a tool call, `registry.call_tool` validates arguments (pydantic) and runs the tool. Bad names or arguments are recorded as `BAD_CALL` (an LLM failure) and fed back.
3. Tool results (typed models or `ToolError`) are appended as `tool` messages. Up to 6 steps.
4. A text reply is the draft answer. The verifier checks it (below). Clarification and refusal are detected by keyword rules on the reply.

LLM failures (bad tool, bad arguments, transport error) are logged separately from data failures (`ToolError` codes such as `ALL_CLOUDY`, `NO_ACTIVE_FARM`, `NO_IMAGERY`).

## Tool contract
| Tool | Inputs | Output | Errors |
|---|---|---|---|
| identify_farm | farm_id or lon/lat | Farm | NOT_FOUND, OUT_OF_AREA |
| search_satellite_images | lon, lat, start, end, max cloud | scene list | INVALID_DATES, NO_IMAGERY |
| get_satellite_image | lon, lat, date, window <= 2 km | bands + valid mask | NO_IMAGERY, ALL_CLOUDY |
| calculate_ndvi_statistics | lon, lat, date, scope farm/window | NDVIStats (with `scope`) | ALL_CLOUDY, NO_ACTIVE_FARM |
| calculate_irrigated_area | lon, lat, date, threshold | AreaResult (ha, window ha) | ALL_CLOUDY |
| compare_temporal_observations | lon, lat, two dates | CompareResult | any of the above |
| summarize_farm_history | lon, lat, range | trend per year | any of the above |
| segment_farm, generate_change_map, filter_cloudy_pixels, calculate_ndvi | see `tools/tools.py` | mask / map / arrays | |

## Provenance model
Every result carries `Provenance`: STAC item ids, acquisition datetimes, valid-pixel fraction, CRS, collection, baseline offset flag, requested date, actual date, offset in days and number of scenes considered. Scene selection takes the best scene within +/-15 days with valid fraction >= 0.8; otherwise `ALL_CLOUDY`.

## Farm statistics versus window statistics
`calculate_ndvi_statistics` defaults to `scope="farm"`: only the 4-connected component with NDVI > 0.3 that contains the query point, at least 100 pixels (1 ha). If there is none the tool returns `NO_ACTIVE_FARM`. `scope="window"` averages every valid pixel of the 2 km window and is labelled so in the result. (Earlier output averaged the window and reported bare-soil values for a farm; regression test `test_farm_scope_excludes_bare_soil`.) A component can merge touching fields, so area is an upper bound for a single pivot.

## Grounding verifier (`agent/verifier.py`)
After the LLM drafts an answer, every number is extracted and compared with all numbers in that conversation's tool outputs. Accepted: rounding to the printed precision, ha / m2 / km2 conversion, percent / fraction. Dates, years and STAC ids are ignored. Any unsupported number triggers one rewrite request listing those numbers. The before and after result is stored in `AgentResult.verifier`. The verifier checks that numbers exist in tool output; it does not check that they are attached to the right quantity.
