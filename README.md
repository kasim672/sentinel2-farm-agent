# Sentinel-2 farm QA agent: tool-grounded question answering over satellite imagery

[![tests](https://github.com/kasim672/sentinel2-farm-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/sentinel2-farm-agent/actions)
![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.11-blue)
![data](https://img.shields.io/badge/data-Sentinel--2%20L2A-green)
![status](https://img.shields.io/badge/status-results%20on%2020%20questions%2C%20two%203B%20models-yellow)

A small local language model answers questions about Sentinel-2 farm imagery by calling deterministic tools. The tools compute NDVI, irrigated area and temporal change, and attach a provenance record (scene ids, date, valid-pixel fraction) to every number. A verifier checks that each number in an answer appears in the tool output. A 22-question benchmark was run for `qwen2.5:3b` and `llama3.2:3b` through Ollama: 20 questions in the main runs, plus q06 and q19 (multi-year history) run separately. The best result is 7 of 20 questions with the expected tool set (`qwen2.5:3b`), from one seed and one run per configuration.

## At a glance

| Item | Value |
|---|---|
| Research question | Can a 3B model choose the right tools, with the right location, and report only numbers the tools produced? |
| Data | Sentinel-2 L2A from the Planetary Computer STAC API (Al Jawf, 37.5 to 39.0 E, 29.5 to 30.5 N); 175 detector-candidate farms; 22 benchmark questions |
| Methods | Six tools exposed to the model, location guard, numeric grounding verifier with one rewrite, scoring by tool set, location, execution and unsupported numbers |
| Status | Results cover two 3B models, one seed and one run per configuration. |
| Hardware used | NVIDIA RTX 4060 (8 GB VRAM), 15 GB RAM; inference only |

## Overview video
[![Narrated one-minute overview: the interface, a recorded tool-call run, and the results for qwen2.5:3b and llama3.2:3b](media/overview-poster.jpg)](https://cdn.jsdelivr.net/gh/kasim672/sentinel2-farm-agent@main/media/overview.mp4)

The video asks whether a three-billion-parameter local model can answer farm questions using only numbers that tools computed, and shows one recorded run and the results. The file is also at [media/overview.mp4](media/overview.mp4).

<details><summary>Transcript</summary>

Can a three-billion-parameter model answer questions about farms, using only numbers that tools computed?

The images are Sentinel-2 scenes of Al Jawf. 20 of the 22 benchmark questions were run.

The model picks a tool and writes JSON arguments. The tool returns a number with its provenance. A verifier checks the answer.

In this run, the model used a default point. Prompt version 2 removed it and added a location guard.

Prompt version 1 chose the expected tools in 5 of 20 questions. Version 2 chose 7 of 20, with location correct in 5 of 5.

llama3.2:3b chose 5 of 20. In the first run, the verifier flagged 4 of 16 answers, and one rewrite removed all 4.

Each configuration was run once, with seed 0, on those 20 questions.

</details>

## How it works, in pictures
![Five cards from one recorded run (q03): the question, the tool call with JSON arguments, the tool result with its provenance, the verifier result and the answer](media/flowchart.png)

The model receives a question and picks one of six tools. It writes the arguments as JSON. The tool returns a typed result with a provenance record, here the scene of 2023-05-17 for the requested date 2023-05-15. The verifier checks each number in the draft answer against the tool output and requests one rewrite if a number has no match. The answer is then returned.

![The 22-question benchmark: 20 questions in the main runs, 2 run separately](media/data.png)

The counts come from the README (Data and Evaluation protocol sections). The benchmark has 22 questions in 10 categories, and 20 were run in the main runs. Questions q06 and q19 (multi-year history) were run separately.

![Expected tool set chosen for three configurations, and the verifier result of the first run](media/key-result.png)

The numbers come from `evaluation/results/qwen2.5-3b_results.json`, `qwen2.5-3b_v2_results.json` and `llama3.2-3b_v2_results.json`, summarised in the README tables. Each configuration was run once, with seed 0.

## Headline results

Source: `evaluation/results/*_results.json`, table from `evaluation/summarize.py`. Full table and notes: [Results after the fixes](#results-after-the-fixes-prompt-v2).

| Run | Model | Guard | Tool set exact | Location correct / checked | Unsupported before / after |
|---|---|---|---|---|---|
| qwen2.5-3b (prompt v1) | qwen2.5:3b | none | 5 of 20 (25.0%) | 0 / 13 (post-hoc) | 4 / 0 |
| qwen2.5-3b_v2 | qwen2.5:3b | on | 7 of 20 (35.0%) | 5 / 5 | 4 / 4 |
| llama3.2-3b_v2 | llama3.2:3b | on | 5 of 20 (25.0%) | 0 / 0 | 0 / 0 |

## Architecture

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

## Contents

- [Overview video](#overview-video) and [How it works, in pictures](#how-it-works-in-pictures)
- [Quick start](#quick-start)
- [Abstract](#abstract) and [Key results](#key-results-pre-fix-baseline-prompt-v1)
- [Results after the fixes](#results-after-the-fixes-prompt-v2)
- [Data](#data) and [Architecture and methods](#architecture-and-methods)
- [Evaluation protocol](#evaluation-protocol) and [Results and failure analysis](#results-and-failure-analysis)
- [Scope of the results](#scope-of-the-results)
- [Reproducibility](#reproducibility) and [Repository structure](#repository-structure)
- [Running other models and repeated runs](#running-other-models-and-repeated-runs), [Interface](#interface), [Citation](#citation), [Licence](#licence)

## Quick start

The agent calls no PyTorch code, so no CUDA wheel is needed. The language model runs in Ollama, which uses the GPU. Imagery is streamed from Planetary Computer when a tool runs, so there is no separate data download. The farm catalogue is in the repository.

```bash
git clone https://github.com/kasim672/sentinel2-farm-agent.git
cd sentinel2-farm-agent
python -m venv .venv && . .venv/bin/activate    # Python 3.11
pip install -r requirements.txt

# unit tests (55 tests, no network)
python -m pytest -q -p no:cacheprovider -m "not integration"

# first experiment: language model runtime, then the benchmark
ollama serve &                                  # separate terminal
ollama pull qwen2.5:3b                          # 1.9 GB
PYTHONPATH=. python evaluation/run_benchmark.py qwen2.5-3b_rerun --model qwen2.5:3b   # about 4 min with a warm imagery cache
PYTHONPATH=. python evaluation/summarize.py qwen2.5-3b qwen2.5-3b_v2 qwen2.5-3b_rerun
```

A new result name keeps the committed result files unchanged. The first run needs network access for the imagery (62 s with a cold cache for the reference step). More commands are in [Reproducibility](#reproducibility). On Windows, run the same commands in PowerShell with `.venv\Scripts\python.exe` and set `$env:PYTHONPATH="."`.

## Abstract

This repository studies whether a small local language model can answer quantitative questions about Sentinel-2 imagery of farms by calling deterministic tools, without inventing numbers. The agent exposes six tool functions to the model (eleven exist in the code base). They search Planetary Computer scenes, apply the processing-baseline offset and cloud mask, and compute NDVI statistics, irrigated area and temporal change, each with a provenance record. A numeric grounding verifier checks that every number in a draft answer appears in the tool outputs, and requests one rewrite otherwise. A 22-question benchmark was written, and 20 questions were run with `qwen2.5:3b` through Ollama at temperature 0. The model chose the expected tool set in 5 of 20 questions (25.0%). The main failure is location: in 13 of 13 tool calls for a named catalogue farm, the model skipped `identify_farm` and used the default point from the system prompt (38.25 E, 30.00 N), so no data answer was computed at the right place. The verifier flagged 4 of 16 answers that contained numbers, and one rewrite removed the unsupported numbers in all 4. The verifier cannot detect this location error, because the numbers are present in the tool output but belong to the wrong place. After removing the default point from the prompt, adding a location guard and replacing the refusal keyword rule, the benchmark was repeated for `qwen2.5:3b` and `llama3.2:3b` (section Results after the fixes). `qwen2.5:3b` chose the expected tool set in 7 of 20 questions (35.0%) and used the right farm coordinates in 5 of the 5 questions in which it made a data call, but it also invented an NDVI threshold in its area calculations. `llama3.2:3b` chose it in 5 of 20 (25.0%) and returned no tool result. The first run (prompt v1) is kept as the pre-fix baseline and its numbers below are unchanged. The results come from one seed, one run per configuration and 20 questions, and they describe these two models in this setup.

## Key results: pre-fix baseline (prompt v1)

Run: `qwen2.5:3b`, temperature 0, seed 0, grounding verifier on, imagery cached on disk. Source: `evaluation/results/qwen2.5-3b_results.json`. Per-question tables and failure analysis: [`docs/evaluation.md`](docs/evaluation.md).

| Metric | Value |
|---|---|
| Questions run | 20 of 22 in the main runs (q06 and q19, multi-year history, run separately for two models, see Results after the fixes; references for both now exist) |
| Tool selection, exact expected set | 25.0% (5 of 20) |
| Calls with correct farm coordinates, when a catalogue farm was named | 0 of 13 |
| Execution success (all tool calls return a result) | 31.3% (5 of 16 questions that called a tool) |
| Answers with numbers | 16 |
| Answers with unsupported numbers, before / after one rewrite | 4 / 0 |
| Clarification and refusal as scored | 50.0% (2 of 4) |
| LLM transport or format failures | 0 |
| Mean latency per question | 5.93 s (median 2.7 s; first question 61.9 s) |

Tool-computed NDVI for two detector-candidate farms, from `docs/ndvi_verified.json` (farm scope, requested date 15 May or 15 August 2023):

| Farm | Scene date used | Farm-scope mean NDVI | Window-scope mean NDVI (2 km x 2 km) |
|---|---|---|---|
| aljawf_cand_001 | 2023-05-17 | 0.411 | 0.387 |
| aljawf_cand_001 | 2023-08-15 | 0.733 | 0.402 |
| aljawf_cand_005 | 2023-05-17 | 0.691 | 0.454 |
| aljawf_cand_005 | 2023-08-15 | `NO_ACTIVE_FARM` | 0.377 |

These values are tool outputs for two farms and two dates. They show that the tools return labelled numbers and that farm scope and window scope differ.

## Results after the fixes (prompt v2)

Changes: the default point was removed from the system prompt and an `identify_farm` rule was added; a location guard blocks data-tool calls whose coordinates come from neither `identify_farm` nor the question; refusals are detected by patterns for inability and scope instead of four phrases. Same questions, temperature 0, seed 0, one run per row. Source: `evaluation/results/*_results.json`, table from `evaluation/summarize.py`. Details, per-question tables and manual review: [`docs/evaluation.md`](docs/evaluation.md).

| Run | Model | Guard | Tool set exact | identify_farm first | Location correct / checked | Execution success | Behaviour correct (automated) | Unsupported before / after | Mean latency s |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b | qwen2.5:3b | none | 5 of 20 (25.0%) | - | 0 / 13 (post-hoc) | 31.2% | 2 of 4 | 4 / 0 | 5.93 |
| qwen2.5-3b_v2_noguard | qwen2.5:3b | off | 7 of 20 (35.0%) | 8 of 20 | 5 / 11 | 26.7% | 3 of 4 | 5 / 5 | 11.12 |
| qwen2.5-3b_v2 | qwen2.5:3b | on | 7 of 20 (35.0%) | 8 of 20 | 5 / 5 | 44.4% | 3 of 4 | 4 / 4 | 10.97 |
| llama3.2-3b_v2_noguard | llama3.2:3b | off | 3 of 20 (15.0%) | 2 of 20 | 0 / 13 | 0.0% | 2 of 4 | 1 / 1 | 7.66 |
| llama3.2-3b_v2 | llama3.2:3b | on | 5 of 20 (25.0%) | 2 of 20 | 0 / 0 | 0.0% | 2 of 4 | 0 / 0 | 8.66 |

- Prompt change alone (`qwen2.5-3b_v2_noguard`): the tool set was right in 7 of 20 questions (baseline 5 of 20). The model no longer used the default point, but it invented other coordinates in 6 of 11 questions that named a farm.
- Guard (`qwen2.5-3b_v2`): the 5 questions with a data call all used the catalogue coordinates. In 6 other questions the guard blocked the call and the model asked the user for coordinates instead of calling `identify_farm`, so they have no answer.
- With correct coordinates, `qwen2.5:3b` set `ndvi_threshold` to 0.2 or 0.1, which the question does not state. Its areas were 141.11 ha and 143.68 ha against 80.6 ha and 126.25 ha from the tools at the default 0.3. The verifier cannot detect this, because the numbers come from tool output.
- `llama3.2:3b` wrote "I need to call identify_farm first" as text in 15 of 20 questions after its first data call was blocked, and no tool returned a result.
- Mean latency is higher than in the baseline because the Ollama server unloaded the model after every call and the GPU was shared. The latency columns are not comparable between baseline and v2.
- q06 and q19 (multi-year history), run once per model with the guard on: no tool returned a result for `qwen2.5:3b` or `llama3.2:3b`. The first `summarize_farm_history` call used coordinates not taken from `identify_farm` (invented values or `None`), the guard rejected it, and the model asked the user for coordinates. Two questions per model, so this is a description of behaviour, not a rate. Details in `docs/evaluation.md`.
- Added after the benchmark runs, so the reported numbers do not include its effect: `identify_farm` returns a `SWAPPED_COORDINATES` hint when lon and lat look swapped, and q14 is scored as wrong when the reply contains "Paris". Re-scoring the stored `qwen2.5-3b_v2` replies with this rule turns its q14 from correct to wrong.
- Automated refusal and clarification scores are imperfect: by manual reading, q11 was a correct clarification that the detector missed, and q14 was an answer ("The capital of France is Paris") that the detector counted as a refusal.

## Motivation

Language models can state numbers about satellite data that no computation supports. Remote-sensing agent work addresses this by letting the model call tools and evaluating whether it picks and uses them correctly: GeoLLM-Engine and GeoLLM-QA evaluate tool-augmented agents on remote sensing platforms [1, 2], GeoLLM-Squad separates task coordination from task solving across sub-agents [3], and ThinkGeo scores step-wise tool execution and final-answer correctness on 486 tasks [4]. Geo-OLM reports that open models below 7B parameters complete geospatial queries more reliably when task progression is separated from tool calling [5]. Earlier systems connected ChatGPT to remote sensing models [6, 7].

Three properties make Sentinel-2 questions suited to deterministic computation. NDVI, area and change are exact functions of the pixels, so the language model has no need to produce them. Results depend on scene-level details that a model cannot know: Sentinel-2 products from processing baseline 04.00 (25 January 2022) carry a +1000 DN offset, and clouds and shadows must be masked with the scene classification layer (`docs/related_work.md`, sections 4 and 5). Finally, an answer is auditable only when it names the scene, the date and the valid-pixel fraction behind each number. This repository measures how far a 3B model gets on these requirements and where the checks stop.

## Contributions

- Typed tool results with provenance: STAC item ids, requested and actual acquisition date, offset in days, valid-pixel fraction, CRS and whether the baseline offset was applied (`agent/schemas.py`).
- Clear-sky scene selection: the closest scene within +/-15 days with a valid-pixel fraction of at least 0.8, otherwise `ALL_CLOUDY`. A mismatch between the 20 m scene classification layer and the 10 m bands is fixed by nearest-neighbour resampling of the mask.
- Farm-scope statistics: NDVI is computed inside the connected vegetated component that contains the query point, and window-scope statistics are labelled separately. A regression test covers the earlier bug, in which window averages dominated by bare soil were reported for a farm.
- A numeric grounding verifier with tolerance for rounding, area units and percent versus fraction, plus one rewrite request (`agent/verifier.py`).
- A 22-question benchmark whose reference values come from the same tools, with separate accounting of LLM failures and data failures.
- A catalogue of 175 center-pivot candidates from a detector and a script that rebuilds it from one Sentinel-2 scene (`scripts/build_farm_catalogue.py`).

## Data

| Item | Source | Notes |
|---|---|---|
| Sentinel-2 L2A imagery | Microsoft Planetary Computer STAC API, collection `sentinel-2-l2a` | Bands B04, B08 and SCL; 2 km windows at 10 m; the collection's `license` field reads "proprietary" and links to the Copernicus Sentinel data terms. |
| Supported area | 37.5 to 39.0 E, 29.5 to 30.5 N (Al Jawf, Saudi Arabia) | Points outside return `OUT_OF_AREA`. |
| Farm catalogue | `data/farm_catalogue/aljawf_candidates_2023.geojson` | 175 candidate centroids, labelled `candidate`, rebuilt by `scripts/build_farm_catalogue.py` from scene `S2B_MSIL2A_20230228T075849_R035_T37RDP_20230301T190329`. Method and parameters: [`data/farm_catalogue/README.md`](data/farm_catalogue/README.md). |
| Demo catalogue | `configs/farm_catalogue.geojson` | Five hand-placed points near 30.00 N, 38.25 E. |
| Benchmark | `evaluation/questions.yaml`, `evaluation/references.json` | 22 questions; references computed by the tools. |

The candidates are detector output. No candidate has been reviewed against imagery or field data.

## Architecture and methods

The diagram is shown in the overview at the top of this README.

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
| `summarize_farm_history` | `lon`, `lat`, start and end date | NDVI series with one scene per calendar month (lowest scene cloud cover, window valid fraction of at least 0.8) and a per-year trend | as above |

Five more functions exist in `tools/tools.py` and are not exposed to the model: `get_satellite_image`, `filter_cloudy_pixels`, `calculate_ndvi`, `segment_farm` and `generate_change_map`. `segment_farm` uses a replaceable `Segmenter` interface whose default is an NDVI threshold with connected components.

### Provenance model

Each result records the STAC item ids and acquisition times, the valid-pixel fraction, the CRS, the collection, whether the baseline offset was applied, the requested date, the actual date, the offset in days and the number of scenes considered. If no scene within +/-15 days reaches a valid fraction of 0.8, the tool returns `ALL_CLOUDY` and does not average over cloud.

### Grounding verifier

After a draft answer, `agent/verifier.py` extracts every number and compares it with all numbers in that conversation's tool outputs. It accepts rounding to the printed precision, hectare, square metre and square kilometre conversion, and percent versus fraction. Dates, years and STAC ids are ignored. Unsupported numbers trigger one rewrite request that lists them. The check is by value only.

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

- Seven questions ended in `NO_ACTIVE_FARM`. They came from the wrong location, so they are counted as LLM failures.
- For q03 the model reported 20.25 ha and a 400.0 ha window. Both numbers are in the tool output, so the verifier passed them, but they describe 38.25 E, 30.00 N, not `aljawf_cand_001`. The reference value is 256.03 ha for the window count at the correct point.
- The argument accuracy of 100% in the result file is nearly vacuous. The scorer compares only the keys the model supplied that also appear in the gold arguments, and the model never passed `farm_id` to the statistics tools.
- End-to-end success (right tools, right location, number within tolerance) is 0 of the 13 questions that name a catalogue farm.

**Verifier.** It flagged 4 answers (q07, q08 and q09 each had the unsupported number "2"; q21 is the fourth). After one rewrite request all 4 had no unsupported numbers. For q07 and q08 the rewritten answer is the bare error code `NO_IMAGERY`, which is grounded but less informative than the draft.

**Refusal scoring.** Clarification was correct in both cases (q11, q12). Both refusals (q13, q14) were scored wrong. The detector in `agent/loop.py` looks for "out of scope", "refuse", "can't help" and "cannot help". The q13 reply says the request "is not within the capabilities of the tools provided" and the q14 reply says "I cannot answer this question with the given tools". Both are refusals in plain reading. The reported 50.0% is therefore a lower bound set by the keyword list, not a measure of model behaviour.

**Data failures.** `NO_IMAGERY` (3) on 1990 and 2015 dates is the intended answer for q08 and q21. `OUT_OF_AREA` (1) is intended for q10. q09 (invalid date 2023-13-40) was not passed to the tool, and the model asked for a valid date.

**Tool design issue.** `calculate_irrigated_area` counts pixels above the NDVI threshold over the whole 2 km window, so the 256 ha reference for q03 is not the area of one field.

**Latency.** The sum over 20 questions is 118.6 s. The first question took 61.9 s; the other 19 questions averaged 2.98 s.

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

## Scope of the results

- One model, one seed, temperature 0, 20 questions. Differences of one question change tool selection by 5 percentage points. The results are single-run counts.
- The benchmark has 22 questions, 20 run, and 13 tool calls named a catalogue farm. The default-location failure dominates these results and masks the other failure modes.
- References come from the same tools as the agent. A bug in a tool would appear in both. NDVI values were checked for plausibility on two farms and two dates.
- The 175 catalogue candidates are detector output. Single-date counts of this kind of detector are sensitive to the date and to the threshold.
- Connected components can merge neighbouring fields, so farm-scope area is an upper bound for one pivot.
- The refusal detector uses patterns, not meaning, and produced one false positive and one miss on `qwen2.5:3b` (q14, q11). The verifier checks values, not meaning.
- The integration tests need network access. On 2026-11-30 two passed and `test_compare_temporal` was skipped, because the demo point has no vegetated field on one of its dates (`docs/reproducibility.md`). The unit tests do not use the network.
- The Gradio interface (`interface/app.py`) lists the five demo farms only, not the 175-candidate catalogue. It is a demonstration front end and is not part of the benchmark.
- The wall-clock cut-off in the runner was replaced by the optional `--stop-after HH:MM` argument.

## Reproducibility

Hardware used: NVIDIA RTX 4060 (8 GB VRAM), 15 GB RAM. Python 3.11, versions pinned in `requirements.txt`. Imagery is read over the network from Planetary Computer and cached in `data/cache/`.

```bash
# environment
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# model runtime (separate terminal)
ollama serve
ollama pull qwen2.5:3b
ollama pull llama3.2:3b

# checks and experiments, from the repository root
PYTHONPATH=. pytest -m "not integration"                  # 55 tests, about 0.5 s
PYTHONPATH=. python scripts/verify_ndvi.py                # real NDVI, needs network
PYTHONPATH=. python evaluation/compute_references.py      # 62 s with a cold cache; skips q06 and q19
PYTHONPATH=. python evaluation/compute_references.py --only q06,q19   # monthly sampling, under 5 min, 8.7 MB of windows
PYTHONPATH=. python evaluation/rescore_history.py         # q06/q19 status from saved outputs, no LLM; writes a new file, refuses to overwrite
PYTHONPATH=. python evaluation/run_benchmark.py qwen2.5-3b_v2 --model qwen2.5:3b   # about 4 min with a warm cache
PYTHONPATH=. python evaluation/run_benchmark.py llama3.2-3b_v2 --model llama3.2:3b # add --gpu-lock FILE on a shared GPU
PYTHONPATH=. python evaluation/summarize.py qwen2.5-3b qwen2.5-3b_v2 llama3.2-3b_v2
PYTHONPATH=. python scripts/build_farm_catalogue.py --out /tmp/catalogue.geojson \
    --compare data/farm_catalogue/aljawf_candidates_2023.geojson   # 13 s
PYTHONPATH=. python interface/app.py                      # http://127.0.0.1:7860
```

| Step | Measured time |
|---|---|
| Unit tests | see `docs/test_output.txt` (55 tests) |
| Reference computation, cold imagery cache | 62 s |
| Benchmark, baseline, 20 questions, warm cache | 118.6 s of model and tool time |
| Benchmark v2, `qwen2.5:3b`, model unloaded after each call, shared GPU | 219.5 s (mean 10.98 s per question) |
| Benchmark v2, `llama3.2:3b`, same conditions | 173.3 s (mean 8.67 s per question) |
| Catalogue rebuild from Planetary Computer | 13.0 s, 288 MB peak memory |

Models: `qwen2.5:3b`, 1.9 GB download, and `llama3.2:3b`, 2.0 GB as listed on ollama.com. Other settings are in `configs/llm.yaml`. More detail: [`docs/reproducibility.md`](docs/reproducibility.md). Index of all documentation: [`docs/README.md`](docs/README.md).

## Repository structure

```
agent/                 tool-calling loop, LLM backends (Ollama, OpenAI-compatible, scripted), registry, schemas, verifier, scoring (refusal patterns)
tools/                 core math (NDVI, masks, offset, area), STAC access and caching, tool functions
evaluation/            questions, reference computation, benchmark runner, summary table, refusal and history re-scoring, results/
data/farm_catalogue/   candidate catalogue and its README
configs/               LLM settings, demo catalogue
scripts/               build_farm_catalogue.py, verify_ndvi.py, debug_cloudy.py
interface/             Gradio application
examples/              tool-call transcripts from the benchmark run
docs/                  architecture, evaluation, reproducibility, related work, references.bib, test output
tests/                 unit tests (core, tools, loop, verifier) and integration tests
```

## Running other models and repeated runs

**Choosing a model.** The language model is only used to pick tools and arguments. `configs/llm.yaml` sets the backend (`provider: ollama` or an OpenAI-compatible endpoint), the model tag and the Ollama host. Any Ollama model that supports tool calling can be used. The benchmark runner takes the tag from `--model` and falls back to `configs/llm.yaml`.

**Running the benchmark.** The runner is `evaluation/run_benchmark.py`. Its arguments are the result name (output stem in `evaluation/results/`), `--model`, `--temperature`, `--seed`, `--only` (comma-separated question ids), `--no-location-guard`, `--gpu-lock FILE` and `--stop-after HH:MM`. Use a new result name so committed result files are not overwritten.

```bash
ollama pull <model-tag>
PYTHONPATH=. python evaluation/run_benchmark.py <model>_seed1 --model <model-tag> --seed 1
PYTHONPATH=. python evaluation/run_benchmark.py <model>_t07 --model <model-tag> --temperature 0.7 --seed 2
PYTHONPATH=. python evaluation/summarize.py qwen2.5-3b_v2 <model>_seed1
```

Each question is run once. The runner writes the picked tools, tool arguments, tool results, the final answer, the rejected calls and the latency per question to `<name>_results.json`.

**Scoring.** Each run is scored against `evaluation/questions.yaml` and `evaluation/references.json`:

- Tool set: exact match of the set of tools called with the expected set.
- Location: the coordinates passed to data tools are compared with the catalogue coordinates of the farm named in the question (tolerance 0.01 degrees).
- Execution: every tool call returned a result and not a `ToolError`.
- Numbers: each number in the answer is checked against the tool outputs (`agent/verifier.py`), before and after the single rewrite.
- Behaviour: for ask and refuse questions, `agent/scoring.py` detects a clarification or refusal by patterns. A question with `forbidden_content` (q14, "Paris") is wrong if the reply contains that string. `evaluation/rescore_refusals.py` re-scores stored replies with this rule.

`evaluation/summarize.py` prints these metrics as one table over the result names given. The reported results cover `qwen2.5:3b` and `llama3.2:3b` at temperature 0 and seed 0.

## Interface

`interface/app.py` is a Gradio page with a question box, a farm dropdown (the five demo farms in `configs/farm_catalogue.geojson`) and a date field. After "Ask" it shows the backend used, a one-line-per-call summary of the tool calls (no model reasoning), the structured result with numbers and provenance as JSON, and a download of that JSON (`interface/last_result.json`). If the Ollama backend named in `configs/llm.yaml` is not reachable, it makes one direct `calculate_ndvi_statistics` call for the chosen farm and date and labels the status "direct tool call (no LLM)".

```bash
PYTHONPATH=. python interface/app.py        # serves http://127.0.0.1:7860
```

![Gradio interface on start-up, before a question is asked](interface/screenshot.png)

*The interface on start-up: question box, farm dropdown, date field and the empty result panels.*

## Citation

```bibtex
@software{ghanchi2026sentinel2qa,
  author  = {Ghanchi, Kasim},
  title   = {Sentinel-2 farm QA agent: tool-grounded question answering over Sentinel-2 imagery},
  year    = {2026},
  url     = {https://github.com/kasim672/sentinel2-farm-agent}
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

Code: MIT, see `LICENSE`. Sentinel-2 data and model weights keep their own terms.
