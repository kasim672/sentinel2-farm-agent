# Sentinel-2 farm QA agent: tool-grounded question answering over satellite imagery

[![tests](https://github.com/kasim672/sentinel2-farm-qa-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/sentinel2-farm-qa-agent/actions)
![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.11-blue)
![data](https://img.shields.io/badge/data-Sentinel--2%20L2A-green)

## Abstract

This repository studies whether a small local language model can answer quantitative questions about Sentinel-2 imagery of farms by calling deterministic tools, without inventing numbers. The agent exposes six tool functions to the model (eleven exist in the code base). They search Planetary Computer scenes, apply the processing-baseline offset and cloud mask, and compute NDVI statistics, irrigated area and temporal change, each with a provenance record. A numeric grounding verifier checks that every number in a draft answer appears in the tool outputs, and requests one rewrite otherwise. A 22-question benchmark was written, and 20 questions were run with `qwen2.5:3b` through Ollama at temperature 0. The model chose the expected tool set in 5 of 20 questions (25.0%). The main failure is location: in 13 of 13 tool calls for a named catalogue farm, the model skipped `identify_farm` and used the default point from the system prompt (38.25 E, 30.00 N), so no data answer was computed at the right place. The verifier flagged 4 of 16 answers that contained numbers, and one rewrite removed the unsupported numbers in all 4. The verifier cannot detect this location error, because the numbers are present in the tool output but belong to the wrong place. The results come from one model, one seed and 20 questions, and they are not a general ranking of models.

## Key results

Run: `qwen2.5:3b`, temperature 0, seed 0, grounding verifier on, imagery cached on disk. Source: `evaluation/results/qwen2.5-3b_results.json`. Per-question tables and failure analysis: [`docs/evaluation.md`](docs/evaluation.md).

| Metric | Value |
|---|---|
| Questions run | 20 of 22 (q06 and q19, multi-year history, not run) |
| Tool selection, exact expected set | 25.0% (5 of 20) |
| Calls with correct farm coordinates, when a catalogue farm was named | 0 of 13 |
| Execution success (all tool calls return a result) | 31.3% (5 of 16 questions that called a tool) |
| Answers with numbers | 16 |
| Answers with unsupported numbers, before / after one rewrite | 4 / 0 |
| Clarification and refusal as scored | 50.0% (2 of 4) |
| LLM transport or format failures | 0 |
| Mean latency per question | 5.93 s (median 2.7 s; first question 61.9 s) |

Tool-computed NDVI for two unreviewed candidate farms, from `docs/ndvi_verified.json` (farm scope, requested date 15 May or 15 August 2023):

| Farm | Scene date used | Farm-scope mean NDVI | Window-scope mean NDVI (2 km x 2 km) |
|---|---|---|---|
| aljawf_cand_001 | 2023-05-17 | 0.411 | 0.387 |
| aljawf_cand_001 | 2023-08-15 | 0.733 | 0.402 |
| aljawf_cand_005 | 2023-05-17 | 0.691 | 0.454 |
| aljawf_cand_005 | 2023-08-15 | `NO_ACTIVE_FARM` | 0.377 |

These values were not compared with ground truth. They show that the tools return plausible, labelled numbers and that farm scope and window scope differ.

## Motivation

Language models can state numbers about satellite data that no computation supports. Remote-sensing agent work addresses this by letting the model call tools and evaluating whether it picks and uses them correctly: GeoLLM-Engine and GeoLLM-QA evaluate tool-augmented agents on remote sensing platforms [1, 2], GeoLLM-Squad separates task coordination from task solving across sub-agents [3], and ThinkGeo scores step-wise tool execution and final-answer correctness on 486 tasks [4]. Geo-OLM reports that open models below 7B parameters complete geospatial queries more reliably when task progression is separated from tool calling [5]. Earlier systems connected ChatGPT to remote sensing models [6, 7].

Three properties make Sentinel-2 questions suited to deterministic computation. NDVI, area and change are exact functions of the pixels, so the language model has no need to produce them. Results depend on scene-level details that a model cannot know: Sentinel-2 products from processing baseline 04.00 (25 January 2022) carry a +1000 DN offset, and clouds and shadows must be masked with the scene classification layer (`docs/related_work.md`, sections 4 and 5). Finally, an answer is auditable only when it names the scene, the date and the valid-pixel fraction behind each number. This repository measures how far a 3B model gets on these requirements and where the checks stop.

## Contributions

- Typed tool results with provenance: STAC item ids, requested and actual acquisition date, offset in days, valid-pixel fraction, CRS and whether the baseline offset was applied (`agent/schemas.py`).
- Clear-sky scene selection: the closest scene within +/-15 days with a valid-pixel fraction of at least 0.8, otherwise `ALL_CLOUDY`. A mismatch between the 20 m scene classification layer and the 10 m bands is fixed by nearest-neighbour resampling of the mask.
- Farm-scope statistics: NDVI is computed inside the connected vegetated component that contains the query point, and window-scope statistics are labelled separately. A regression test covers the earlier bug, in which window averages dominated by bare soil were reported for a farm.
- A numeric grounding verifier with tolerance for rounding, area units and percent versus fraction, plus one rewrite request (`agent/verifier.py`).
- A 22-question benchmark whose reference values come from the same tools, with separate accounting of LLM failures and data failures.
- A catalogue of 175 unreviewed center-pivot candidates and a script that rebuilds it from one Sentinel-2 scene (`scripts/build_farm_catalogue.py`).

## Data

| Item | Source | Notes |
|---|---|---|
| Sentinel-2 L2A imagery | Microsoft Planetary Computer STAC API, collection `sentinel-2-l2a` | Bands B04, B08 and SCL; 2 km windows at 10 m; the collection's `license` field reads "proprietary" and links to the Copernicus Sentinel data terms. The terms themselves were not read for this README (UNVERIFIED). |
| Supported area | 37.5 to 39.0 E, 29.5 to 30.5 N (Al Jawf, Saudi Arabia) | Points outside return `OUT_OF_AREA`. |
| Farm catalogue | `data/farm_catalogue/aljawf_candidates_2023.geojson` | 175 candidate centroids, `candidate, unreviewed`, rebuilt by `scripts/build_farm_catalogue.py` from scene `S2B_MSIL2A_20230228T075849_R035_T37RDP_20230301T190329`. Method and parameters: [`data/farm_catalogue/README.md`](data/farm_catalogue/README.md). |
| Demo catalogue | `configs/farm_catalogue.geojson` | Five hand-placed points near 30.00 N, 38.25 E. |
| Benchmark | `evaluation/questions.yaml`, `evaluation/references.json` | 22 questions; references computed by the tools. |

The candidates are detector output. No candidate has been reviewed against imagery or field data.

## Architecture and methods

```mermaid
flowchart LR
  U[User question] --> L[LLM via Ollama\nqwen2.5:3b, temperature 0]
  L -->|tool name + JSON arguments| R[registry.call_tool\npydantic validation]
  R --> T[Deterministic tools\ntools/tools.py]
  T --> S[STAC search and signing\nPlanetary Computer]
  T --> C[core.py\nSCL mask, NDVI, area]
  T -->|typed result with Provenance, or ToolError| L
  L -->|draft answer| V[Numeric grounding verifier]
  V -->|all numbers supported| A[Answer with provenance]
  V -->|unsupported numbers| W[One rewrite request] --> L
```

Details: [`docs/architecture.md`](docs/architecture.md).

### Tool contract

The model sees six tools (`agent/registry.py`). All return a typed pydantic result with a `Provenance` record, or a `ToolError` with a code.

| Tool | Inputs | Output | Error codes |
|---|---|---|---|
| `identify_farm` | `farm_id`, or `lon` and `lat` | `Farm` (coordinates, label status) | `NOT_FOUND`, `OUT_OF_AREA` |
| `search_satellite_images` | `lon`, `lat`, start and end date, maximum cloud cover | scene list | `INVALID_DATES`, `NO_IMAGERY` |
| `calculate_ndvi_statistics` | `lon`, `lat`, `date`, `scope` (`farm` or `window`) | `NDVIStats` (mean, median, std, percentiles, pixel count) | `ALL_CLOUDY`, `NO_ACTIVE_FARM`, `NO_IMAGERY`, `OUT_OF_AREA` |
| `calculate_irrigated_area` | `lon`, `lat`, `date`, NDVI threshold | `AreaResult` (hectares above threshold, window hectares) | `ALL_CLOUDY`, `NO_IMAGERY` |
| `compare_temporal_observations` | `lon`, `lat`, `date_a`, `date_b` | `CompareResult` | as above |
| `summarize_farm_history` | `lon`, `lat`, start and end date | per-year NDVI trend | as above |

Five more functions exist in `tools/tools.py` and are not exposed to the model: `get_satellite_image`, `filter_cloudy_pixels`, `calculate_ndvi`, `segment_farm` and `generate_change_map`. `segment_farm` uses a replaceable `Segmenter` interface whose default is an NDVI threshold with connected components.

### Provenance model

Each result records the STAC item ids and acquisition times, the valid-pixel fraction, the CRS, the collection, whether the baseline offset was applied, the requested date, the actual date, the offset in days and the number of scenes considered. If no scene within +/-15 days reaches a valid fraction of 0.8, the tool returns `ALL_CLOUDY` and does not average over cloud.

### Grounding verifier

After a draft answer, `agent/verifier.py` extracts every number and compares it with all numbers in that conversation's tool outputs. It accepts rounding to the printed precision, hectare, square metre and square kilometre conversion, and percent versus fraction. Dates, years and STAC ids are ignored. Unsupported numbers trigger one rewrite request that lists them. The check is by value only. It does not test that a number is attached to the right quantity, farm or date.

## Evaluation protocol

- 22 questions in 10 categories (single-date NDVI, farm area, two-date change, multi-year trend, identification by coordinates, missing imagery, invalid dates, out of area, ambiguous, out of scope). Expected tools, gold arguments, tolerance and expected behaviour (answer, ask or refuse) are in `evaluation/questions.yaml`.
- Reference numbers are computed by the tools in `evaluation/compute_references.py`. They test whether the agent reaches the same value as the tools, not whether the value is correct on the ground.
- Metrics: exact match of the set of called tools, argument check, execution success, numeric absolute and percent error, unsupported numbers before and after the verifier, behaviour correctness for ask and refuse questions, latency.
- LLM failures (bad tool name, bad arguments, transport error) are logged separately from data failures (`ToolError` codes).
- Inference only: `qwen2.5:3b`, temperature 0, seed 0, up to 6 tool steps per question.

## Results and failure analysis

**Tool selection.** The expected set was chosen in 5 of 20 questions: q11, q12, q13 and q14 (no tool expected, none called) and q20 (`identify_farm` only). In every question that needed NDVI, area or change data, the expected set (`identify_farm` plus a data tool) was not produced, because the first tool was missing.

| Category | Questions run | Expected tool set chosen | Mean latency (s) |
|---|---|---|---|
| single_date_ndvi | 4 | 0 | 19.6 (includes the 61.9 s first question) |
| farm_area | 3 | 0 | 3.3 |
| two_date_change | 3 | 0 | 5.9 |
| identify_by_coordinates | 2 | 1 | 2.7 |
| missing_imagery | 2 | 0 | 1.4 |
| invalid_dates | 1 | 0 | 1.9 |
| out_of_area | 1 | 0 | 0.8 |
| ambiguous | 2 | 2 | 0.3 |
| out_of_scope | 2 | 2 | 0.6 |

**Default location, 13 of 13.** The system prompt states that the supported area is near 30.00 N, 38.25 E. For every one of the 13 tool calls whose question named a catalogue farm, the model passed `lon=38.25, lat=30.00` instead of calling `identify_farm`. A post-hoc check against the catalogue coordinates (tolerance 0.01 degrees) found 0 correct. Consequences:

- Seven questions ended in `NO_ACTIVE_FARM`. They came from the wrong location, so they are counted as LLM failures. Whether the correct location would have given data was not tested for all seven (UNVERIFIED).
- For q03 the model reported 20.25 ha and a 400.0 ha window. Both numbers are in the tool output, so the verifier passed them, but they describe 38.25 E, 30.00 N, not `aljawf_cand_001`. The reference value is 256.03 ha for the window count at the correct point.
- The argument accuracy of 100% in the result file is nearly vacuous. The scorer compares only the keys the model supplied that also appear in the gold arguments, and the model never passed `farm_id` to the statistics tools.
- End-to-end success (right tools, right location, number within tolerance) is 0 of the 13 questions that name a catalogue farm.

**Verifier.** It flagged 4 answers (q07, q08 and q09 each had the unsupported number "2"; q21 is the fourth). After one rewrite request all 4 had no unsupported numbers. For q07 and q08 the rewritten answer is the bare error code `NO_IMAGERY`, which is grounded but less informative than the draft.

**Refusal scoring.** Clarification was correct in both cases (q11, q12). Both refusals (q13, q14) were scored wrong. The detector in `agent/loop.py` looks for "out of scope", "refuse", "can't help" and "cannot help". The q13 reply says the request "is not within the capabilities of the tools provided" and the q14 reply says "I cannot answer this question with the given tools". Both are refusals in plain reading. The reported 50.0% is therefore a lower bound set by the keyword list, not a measure of model behaviour.

**Data failures.** `NO_IMAGERY` (3) on 1990 and 2015 dates is the intended answer for q08 and q21. `OUT_OF_AREA` (1) is intended for q10. q09 (invalid date 2023-13-40) was not passed to the tool, and the model asked for a valid date.

**Tool design issue.** `calculate_irrigated_area` counts pixels above the NDVI threshold over the whole 2 km window, so the 256 ha reference for q03 is not the area of one field.

**Latency.** The sum over 20 questions is 118.6 s. The first question took 61.9 s, which probably includes model loading and first imagery access (UNVERIFIED). The mean without it is 2.98 s.

## Example: a grounded answer at the wrong place (q03)

Question: "How many hectares of aljawf_cand_001 were irrigated on 2023-05-15?" (catalogue coordinates 38.27472 E, 30.043299 N).

```
tool call:  calculate_irrigated_area(date="2023-05-15", lat=30, lon=38.25, ndvi_threshold=0.5)
tool result: ok (scene of 2023-05-17, requested date 2023-05-15)
answer:     "On the date of 2023-05-15, 20.25 hectares of the farm aljawf_cand_001 were irrigated. ...
             The area considered for this calculation covers a total of 400.0 hectares."
verifier:   4 numbers, 0 unsupported, no rewrite
```

The numbers come from the tool, and the verifier accepts them. They describe the window around 38.25 E, 30.00 N, and the model attached them to `aljawf_cand_001`. More transcripts: [`examples/transcripts.md`](examples/transcripts.md).

## Validity and limitations

- One model, one seed, temperature 0, 20 questions. Differences of one question change tool selection by 5 percentage points. No confidence interval is reported.
- The benchmark has 22 questions, 20 run, and 13 tool calls named a catalogue farm. The default-location failure dominates these results and masks the other failure modes.
- References come from the same tools as the agent. A bug in a tool would appear in both. NDVI values were checked for plausibility on two farms and two dates only, with no field data.
- The 175 catalogue candidates are unreviewed detector output. Single-date counts of this kind of detector are sensitive to the date and to the threshold.
- Connected components can merge neighbouring fields, so farm-scope area is an upper bound for one pivot.
- The refusal detector is keyword based. The verifier checks values, not meaning.
- Two of three integration tests currently fail because they query the bare-soil demo point with farm scope (`docs/reproducibility.md`). The unit tests do not use the network.
- The Gradio interface (`interface/app.py`) returned HTTP 200 when launched, but a headless screenshot showed only "Loading...". It has not been checked further, and it lists the demo catalogue only.
- The benchmark runner contains a fixed wall-clock cut-off (22:12 local time) that must be removed before repeated runs.

## Reproducibility

Hardware used: NVIDIA RTX 4060 (8 GB VRAM), 15 GB RAM. Python 3.11, versions pinned in `requirements.txt`. Imagery is read over the network from Planetary Computer and cached in `data/cache/`.

```bash
# environment
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# model runtime (separate terminal)
ollama serve
ollama pull qwen2.5:3b

# checks and experiments, from the repository root
PYTHONPATH=. pytest -m "not integration"                  # 30 tests, 0.36 s
PYTHONPATH=. python scripts/verify_ndvi.py                # real NDVI, needs network
PYTHONPATH=. python evaluation/compute_references.py      # 62 s with a cold cache
PYTHONPATH=. python evaluation/run_benchmark.py qwen2.5-3b  # about 2 min with a warm cache
PYTHONPATH=. python scripts/build_farm_catalogue.py --out /tmp/catalogue.geojson \
    --compare data/farm_catalogue/aljawf_candidates_2023.geojson   # 13 s
PYTHONPATH=. python interface/app.py                      # http://127.0.0.1:7860
```

| Step | Measured time |
|---|---|
| Unit tests | 0.36 s |
| Reference computation, cold imagery cache | 62 s |
| Benchmark, 20 questions, warm cache | 118.6 s of model and tool time |
| Catalogue rebuild from Planetary Computer | 13.0 s, 288 MB peak memory |

Model: `qwen2.5:3b`, 1.9 GB download. Other settings are in `configs/llm.yaml`. More detail: [`docs/reproducibility.md`](docs/reproducibility.md).

## Repository structure

```
agent/                 tool-calling loop, LLM backends (Ollama, OpenAI-compatible, scripted), registry, schemas, verifier
tools/                 core math (NDVI, masks, offset, area), STAC access and caching, tool functions
evaluation/            questions, reference computation, benchmark runner, results/
data/farm_catalogue/   candidate catalogue and its README
configs/               LLM settings, demo catalogue
scripts/               build_farm_catalogue.py, verify_ndvi.py, debug_cloudy.py
interface/             Gradio application
examples/              tool-call transcripts from the benchmark run
docs/                  architecture, evaluation, reproducibility, related work, references.bib, test output
tests/                 unit tests (core, tools, loop, verifier) and integration tests
```

## Planned work

- Make `identify_farm` mandatory when a farm id appears in the question, and remove the default coordinates from the system prompt. Re-run the benchmark to separate a prompt effect from a model-size effect.
- Replace the keyword refusal detector with a rule that does not depend on phrasing, then re-score the existing answers.
- Compare other tool-capable models that fit in 8 GB of GPU memory, and repeat runs at non-zero temperature to estimate variation.
- Update the integration tests to use a vegetated candidate farm.
- Run the multi-year history questions (q06, q19).
- Add a trained segmentation model through the `Segmenter` interface, once such a model exists and has been validated on reviewed labels.

## Citation

```bibtex
@software{ghanchi2026sentinel2qa,
  author  = {Ghanchi, Kasim},
  title   = {Sentinel-2 farm QA agent: tool-grounded question answering over Sentinel-2 imagery},
  year    = {2026},
  url     = {https://github.com/kasim672/sentinel2-farm-qa-agent}
}
```

See also `CITATION.cff`. References cited above are listed in `docs/references.bib`:

1. Singh, Fore, Stamoulis. GeoLLM-Engine: A Realistic Environment for Building Geospatial Copilots. arXiv:2404.15500.
2. Singh, Fore, Stamoulis. Evaluating Tool-Augmented Agents in Remote Sensing Platforms. arXiv:2405.00709.
3. Lee et al. Multi-Agent Geospatial Copilots for Remote Sensing Workflows. arXiv:2501.16254.
4. Shabbir et al. ThinkGeo: Evaluating Tool-Augmented Agents for Remote Sensing Tasks. arXiv:2505.23752.
5. Stamoulis, Marculescu. Geo-OLM: Enabling Sustainable Earth Observation Studies with Cost-Efficient Open Language Models and State-Driven Workflows. arXiv:2504.04319.
6. Guo et al. Remote Sensing ChatGPT: Solving Remote Sensing Tasks with ChatGPT and Visual Models. arXiv:2401.09083.
7. Osco et al. The Potential of Visual ChatGPT for Remote Sensing. arXiv:2304.13009.

## Acknowledgements

Contains modified Copernicus Sentinel data (2019 to 2025, as retrieved). Imagery access is through the Microsoft Planetary Computer STAC API. Language models are served locally with Ollama. The agent was developed with the open-source Python geospatial stack (rasterio, odc-stac, pystac-client, scikit-image, pydantic, Gradio).

## Licence

Code: MIT, see `LICENSE`. Sentinel-2 data and model weights keep their own terms. The Qwen2.5-3B model licence was not checked for this README (UNVERIFIED).
