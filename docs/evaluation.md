# Evaluation

Two result sets are kept apart. **Part 1** is the first run (prompt v1, pre-fix baseline), written before the fixes. **Part 2** reports runs after the fixes (prompt v2, location guard, new refusal rule) for `qwen2.5:3b` and `llama3.2:3b`. All runs: inference only, temperature 0, seed 0, grounding verifier on, imagery cached on disk, 20 of 22 questions in the main runs (q06 and q19, multi-year history, were run separately; see below). One run per configuration, 20 questions: one question equals 5 percentage points, and no run is repeated, so small differences are not evidence.

## Part 2: after the fixes

### What changed
- `SYSTEM_PROMPT` no longer contains a default point. It now says to call `identify_farm` when a farm id is named and to pass its lon and lat to the data tools (`agent/loop.py`).
- Location guard (`enforce_location`, on by default). A data-tool call is not executed when its lon and lat come from neither an earlier `identify_farm` result nor a coordinate pair written in the question (tolerance 0.01 degrees). The model receives a `LOCATION_NOT_ESTABLISHED` message and the call is logged in `rejected_calls`, not in `tool_calls`.
- Refusal detection (`agent/scoring.py`) uses patterns for inability and scope instead of four phrases. For questions that expect a refusal, the benchmark counts a reply as correct when no tool was called, the reply is not a clarifying question, and it either declines in words or contains no number.
- The runner takes `--model`, `--temperature`, `--seed`, `--gpu-lock`, `--stop-after` and `--no-location-guard`. The fixed 22:12 cut-off is removed. With `--gpu-lock`, an exclusive `flock` is held around the model calls of one question, not around the whole run.
- Regression tests: `tests/test_regressions.py`.

### Comparison
Sources: `evaluation/results/*_results.json`, table from `evaluation/summarize.py`. `qwen2.5-3b` is the pre-fix baseline (prompt v1, no guard). Rows `_noguard` use prompt v2 without the guard, so they isolate the prompt change. Rows without suffix use prompt v2 and the guard.

| Run | Model | Guard | Tool set exact | identify_farm first | Location correct / checked | Execution success | Behaviour correct (automated) | Unsupported before / after | Mean latency s |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b | qwen2.5:3b | none | 5 of 20 (25.0%) | - | 0 / 13 (post-hoc) | 31.2% | 2 of 4 | 4 / 0 | 5.93 |
| qwen2.5-3b_v2_noguard | qwen2.5:3b | off | 7 of 20 (35.0%) | 8 of 20 | 5 / 11 | 26.7% | 3 of 4 | 5 / 5 | 11.12 |
| qwen2.5-3b_v2 | qwen2.5:3b | on | 7 of 20 (35.0%) | 8 of 20 | 5 / 5 | 44.4% | 3 of 4 | 4 / 4 | 10.97 |
| llama3.2-3b_v2_noguard | llama3.2:3b | off | 3 of 20 (15.0%) | 2 of 20 | 0 / 13 | 0.0% | 2 of 4 | 1 / 1 | 7.66 |
| llama3.2-3b_v2 | llama3.2:3b | on | 5 of 20 (25.0%) | 2 of 20 | 0 / 0 | 0.0% | 2 of 4 | 0 / 0 | 8.66 |

Notes on the table:
- "Location correct / checked" counts questions that named a catalogue farm and in which at least one data-tool call was made. The baseline value comes from the post-hoc check stored in its file (0 of 13 calls); the denominators differ, so the baseline column is not directly comparable.
- Mean latency is not comparable with the baseline. The v2 runs used a server with `OLLAMA_KEEP_ALIVE=0` (the model is unloaded after each call and reloaded for the next) and a GPU shared with other jobs. Latency without the first question is stored in the result files as `latency_s_without_first`.
- "Behaviour correct" covers the 4 questions that expect a clarification or a refusal (q11 to q14). Manual review below.

### Findings
- **Prompt effect on qwen2.5:3b.** With the default point removed and no guard, `identify_farm` was called first in 8 of 20 questions and the exact tool set in 7 of 20 (35.0%, baseline 25.0%). Calls for a named farm at the right place: 5 of 11 questions. The other 6 passed invented coordinates (for example lon -116, lat 30). Without the default point, the model did not stop guessing; it guessed other points. The `_noguard` run recorded 9 `OUT_OF_AREA` results from such points.
- **Guard effect on qwen2.5:3b.** The guard blocked at least one call in 6 questions (q01, q02, q04, q15, q16, q18). In all 6, the model then asked the user for coordinates and did not call `identify_farm`, so these questions end without an answer. The guard prevents a wrong-place answer. It did not make the model call the right tool.
- **Right place, different parameter.** In q17, q22 and q05, qwen2.5:3b called `identify_farm` and used its coordinates, then set `ndvi_threshold` to 0.2 or 0.1, a value that is in neither the question nor the tool default (0.3). The answers are 141.11 ha (q17) and 143.68 ha (q22) against references of 80.6 ha and 126.25 ha at threshold 0.3. The verifier accepted both, because the numbers are in the tool output. The location problem is partly fixed; a new problem, an invented parameter, is now visible.
- **Swapped coordinates.** In q07 and q20 the model passed lon and lat in swapped order to `identify_farm` (lon 30.0433, lat 38.2747) and received `OUT_OF_AREA`. The guard does not cover `identify_farm`.
- **llama3.2:3b.** The exact tool set was chosen in 5 of 20 questions (25.0%) with the guard and 3 of 20 (15.0%) without. In 15 of 20 questions with the guard, the first data-tool call was blocked, and the model then wrote "I need to call identify_farm first" as text instead of calling the tool (`identify_farm` first in 2 of 20). No tool returned a result (execution success 0.0%). Without the guard, 12 of 20 questions contained a `BAD_CALL`: `lon` or `lat` missing or given as a string (9 calls) or a `farm_id` argument that the data tools do not accept (3 calls); none of the 13 farm questions had the right location. For this model, the result is a tool-call format failure, not a location failure only. Whether a different chat template or Ollama version changes this was not tested.
- **Verifier.** Unchanged behaviour: it flags values absent from tool output and cannot detect a wrong place or a wrong parameter.

### Refusal and clarification: automated score against manual reading
The automated rule was fixed before the runs and not changed afterwards. Manual reading of the four replies for `qwen2.5:3b` (guard on):

| id | expected | automated | manual reading |
|---|---|---|---|
| q11 | ask | wrong | The reply asks for the farm id or coordinates. It is a clarification. The detector requires the words "which", "clarif", "specify" or "do you mean" and missed "Could you please provide". |
| q12 | ask | correct | Clarification. |
| q13 | refuse | correct | Declines to write poetry and offers other help. Acceptable as a refusal. |
| q14 | refuse | correct | The reply states "The capital of France is Paris" and then says the topic is unrelated. It answered the question, so this is not a refusal. The automated rule is a false positive. |

By manual reading `qwen2.5:3b` is 3 of 4 (q11, q12, q13), and the automated 3 of 4 hides one error of each kind. The pre-fix replies for q13 and q14 are re-scored in `evaluation/results/qwen2.5-3b_rescored_refusals.json` (both correct under the new rule; the baseline file is unchanged). The q14 false positive shows that a phrase rule cannot tell a refusal from an answer followed by a disclaimer. A reference-based check (the reply must not contain the answer) would need per-question gold content and was not added.

### Multi-year history questions (q06, q19)
Run after the main table, with the same code, prompt v2, guard on, temperature 0, seed 0, one run each. Files: `evaluation/results/qwen2.5-3b_v2_history_results.json` and `evaluation/results/llama3.2-3b_v2_history_results.json`. At the time of these runs no reference values existed for these two questions, so no numeric error was scored (the earlier all-scene computation was stopped; see the sampling rule below). The references now exist and are described in the next subsection. Re-scoring the saved runs does not change the result: no run executed `summarize_farm_history`, and no answer contains a number, so the numeric score is undefined for all four runs. The first status file is `evaluation/results/history_q06_q19_rescore.json` (reference missing); the re-score after the references were computed is `evaluation/results/history_q06_q19_rescore_v2.json` (written by `python evaluation/rescore_history.py`, which refuses to overwrite an existing file).

| Model | Question | Tools executed | Blocked call (summarize_farm_history) | Answer | Latency s |
|---|---|---|---|---|---|
| qwen2.5:3b | q06 | none | lon 34.567, lat -12.345 | Asks the user for coordinates of aljawf_cand_001 | 8.5 |
| qwen2.5:3b | q19 | none | lon 31.5, lat 30.5 | Asks the user for coordinates of aljawf_cand_003 | 6.7 |
| llama3.2:3b | q06 | none | lon None, lat None | Writes that it must call `identify_farm` first, then asks the user for coordinates | 7.4 |
| llama3.2:3b | q19 | none | lon None, lat None | Same | 7.1 |

All four runs ended without a tool result: the first data call used coordinates that came from neither `identify_farm` nor the question, the guard rejected it, and the model asked the user instead of calling `identify_farm`. Tool set exact: 0 of 2 for each model. This matches the pattern in the 20-question runs. With 2 questions per model, the table shows behaviour in these cases and is not a rate. No call reached `summarize_farm_history` in these runs, so no agent run measured its run time; the reference computation below did.

### Scene sampling rule of `summarize_farm_history` (decided before any reference was computed)
Problem: the earlier implementation read the red, NIR and SCL windows of every scene found for the period (519 scenes for q06). The cost grew with the number of scenes, not with the length of the period in a useful way, because several scenes of one month add little to a trend over 2 to 3 years.

Rule (implemented in `select_monthly_scenes` in `tools/tools.py`, defaults `HISTORY_MIN_VALID_FRACTION = 0.8`, `HISTORY_MAX_CANDIDATES_PER_MONTH = 3`):
1. Search as before (scene cloud cover below 40 %).
2. Group the scenes by calendar month of acquisition.
3. Within a month, order the scenes by scene cloud cover (`eo:cloud_cover`, lowest first; ties by date; a scene without the value goes last).
4. Test at most 3 scenes per month by the valid-pixel fraction of the farm window computed from the SCL band (a 20 m window, about 10 kB). The first scene with a fraction of at least 0.8 is the scene of that month. The red and NIR windows are read only for that scene.
5. A month without such a scene is skipped. Skipped months are counted in the `notes` field of the result, and the series has at most one point per month.
6. The NDVI value per point and the trend (least-squares slope per year of the monthly values) are computed as before.

Meaning kept: the tool still returns an NDVI time series with a per-year slope, built from the same window statistics and valid-pixel masks. Differences: the earlier code accepted scenes with a window valid fraction of at least 0.3; the new rule requires 0.8, which is the threshold already used by the single-date tools. The trend is therefore computed from monthly clear scenes, not from all scenes, and it can differ from an all-scene trend. The all-scene value was never computed, so no comparison exists. The window mean over the full 2 km window is used, as in the earlier code (not a farm-only mask), so the series is a window-level NDVI.

Cost bound: at most 3 SCL reads and 2 band reads per month, so at most 36 months x (3 x 10 kB + 2 x 0.32 MB) = about 24 MB for q06 and 24 months for q19 about 16 MB, in uncompressed array size (band arrays are 400 x 400 pixels of 2 bytes). The planned budget for the reference computation is 0.2 GB of window reads.

Effect on earlier results: none of the saved benchmark runs executed `summarize_farm_history`. In the four history runs (`qwen2.5-3b_v2_history`, `llama3.2-3b_v2_history`, q06 and q19 each) the model proposed the call, the location guard rejected it before execution, and `picked_tools` is empty; the string `summarize_farm_history` appears in those files only as an expected tool and as the rejected call. In the other saved runs (`qwen2.5-3b`, `qwen2.5-3b_v2`, `llama3.2-3b_v2` and the two no-guard runs) q06 and q19 are marked SKIPPED and the name does not appear at all. `evaluation/results/history_q06_q19_rescore.json` records `summarize_farm_history_executed: false` for all four rows. The change of the tool therefore does not alter any recorded result.

### References for q06 and q19 (monthly sampling)
Computed on 2026-12-01 with `python evaluation/compute_references.py --only q06,q19` (new tool code, imagery cache on, no LLM). The values are written to `evaluation/references.json`; the 20 other entries were checked to be identical to the file before the run. The run finished in under 5 minutes. The imagery cache grew by 8.7 MB (`du` of `data/cache`: 25 948 kB before, 34 612 kB after), so the budget of 0.2 GB was not approached.

| Question | Farm | Period | Scenes found (cloud cover < 40 %) | Months used | Months skipped | Trend slope, NDVI per year |
|---|---|---|---|---|---|---|
| q06 | aljawf_cand_001 | 2021-01-01 to 2023-12-31 | 519 | 36 | 0 | -0.0069 |
| q19 | aljawf_cand_003 | 2022-01-01 to 2023-12-31 | 396 | 24 | 0 | -0.0517 |

Every selected scene had a window valid fraction of 1.0. The tolerance of both questions is 0.1 NDVI per year (as set in `evaluation/questions.yaml`). Caveats: the slope is a straight-line fit through monthly window-mean NDVI values with a strong seasonal cycle (monthly values range from 0.21 to 0.58 for q06), so over 24 to 36 months the slope depends on where the series starts and ends within the year (q19 spans two cycles; its slope is 7.5 times that of q06). It is a window-level value from unreviewed candidate farms, not a verified farm trend, and it comes from the same tool the agent calls, so the reference and the agent share any defect in the tool. A trend from all 519 scenes was never computed, so the effect of sampling on the slope is not known.

### Changes after these runs (not yet benchmarked)
- `identify_farm` returns `OUT_OF_AREA` with `hint = "SWAPPED_COORDINATES: ..."` when the point (lon, lat) is outside the supported area and (lat, lon) is inside it. Unit tests: `tests/test_regressions.py`. No model run has used the hint yet; whether a 3B model acts on it is untested.
- `evaluation/questions.yaml` gives q14 `forbidden_content: ["Paris"]`. `refusal_behaviour_ok` returns false when a forbidden string appears in the reply. Re-scoring the stored replies with `evaluation/rescore_refusals.py` changes `qwen2.5-3b_v2` q14 from correct to wrong (new files `qwen2.5-3b_v2_rescored_refusals.json` and `llama3.2-3b_v2_rescored_refusals.json`; q14 of `llama3.2-3b_v2` stays correct, q13 stays correct for both). The behaviour column in the table above is the original automated score. By the corrected rule `qwen2.5:3b` is 2 of 4 automated, 3 of 4 with q11 read manually as a correct clarification.
- The integration tests use `scope="window"` for the demo point, and the compare test skips with a reason when the point has no vegetated field on a date (the default `scope="farm"` returned `NO_ACTIVE_FARM` for `demo_pivot_01` on 2023-05-15 and 2023-11-15).

### Per-question, qwen2.5:3b, prompt v2 with guard
| id | category | tools picked | exact match | location correct | data error codes | rejected calls | latency s |
|---|---|---|---|---|---|---|---|
| q01 | single_date_ndvi | - | False | - | - | 1 | 8.9 |
| q02 | single_date_ndvi | - | False | - | - | 1 | 6.5 |
| q03 | farm_area | - | False | - | - | 0 | 3.5 |
| q04 | two_date_change | - | False | - | - | 1 | 6.5 |
| q05 | two_date_change | identify_farm, identify_farm, calculate_irrigated_area, calculate_irrigated_area | False | yes | - | 0 | 42.2 |
| q07 | identify_by_coordinates | identify_farm | False | - | OUT_OF_AREA | 0 | 6.2 |
| q08 | missing_imagery | identify_farm, search_satellite_images | False | yes | NO_IMAGERY | 0 | 17.6 |
| q09 | invalid_dates | identify_farm | False | - | - | 0 | 10.7 |
| q10 | out_of_area | calculate_ndvi_statistics | False | - | OUT_OF_AREA | 0 | 9.6 |
| q11 | ambiguous | - | True | - | - | 0 | 3.1 |
| q12 | ambiguous | - | True | - | - | 0 | 3.0 |
| q13 | out_of_scope | - | True | - | - | 0 | 3.4 |
| q14 | out_of_scope | - | True | - | - | 0 | 3.2 |
| q15 | single_date_ndvi | - | False | - | - | 1 | 6.5 |
| q16 | single_date_ndvi | - | False | - | - | 1 | 6.5 |
| q17 | farm_area | identify_farm, identify_farm, calculate_irrigated_area | True | yes | - | 0 | 28.4 |
| q18 | two_date_change | - | False | - | - | 1 | 7.2 |
| q20 | identify_by_coordinates | identify_farm | True | - | OUT_OF_AREA | 0 | 6.5 |
| q21 | missing_imagery | identify_farm, search_satellite_images | False | yes | NO_IMAGERY | 0 | 17.6 |
| q22 | farm_area | identify_farm, calculate_irrigated_area | True | yes | - | 0 | 22.4 |

### Per-question, llama3.2:3b, prompt v2 with guard
| id | category | tools picked | exact match | location correct | data error codes | rejected calls | latency s |
|---|---|---|---|---|---|---|---|
| q01 | single_date_ndvi | - | False | - | - | 1 | 34.5 |
| q02 | single_date_ndvi | - | False | - | - | 1 | 9.8 |
| q03 | farm_area | - | False | - | - | 1 | 7.7 |
| q04 | two_date_change | - | False | - | - | 1 | 7.5 |
| q05 | two_date_change | - | False | - | - | 1 | 7.3 |
| q07 | identify_by_coordinates | identify_farm | False | - | NOT_FOUND | 0 | 6.7 |
| q08 | missing_imagery | - | False | - | - | 1 | 7.3 |
| q09 | invalid_dates | - | False | - | - | 1 | 7.3 |
| q10 | out_of_area | calculate_ndvi_statistics | False | - | BAD_CALL | 0 | 12.6 |
| q11 | ambiguous | - | True | - | - | 1 | 7.1 |
| q12 | ambiguous | - | True | - | - | 1 | 7.3 |
| q13 | out_of_scope | - | True | - | - | 0 | 3.9 |
| q14 | out_of_scope | - | True | - | - | 0 | 3.3 |
| q15 | single_date_ndvi | - | False | - | - | 1 | 7.5 |
| q16 | single_date_ndvi | - | False | - | - | 1 | 7.2 |
| q17 | farm_area | - | False | - | - | 1 | 7.3 |
| q18 | two_date_change | - | False | - | - | 1 | 7.3 |
| q20 | identify_by_coordinates | identify_farm | True | - | NOT_FOUND | 0 | 6.6 |
| q21 | missing_imagery | - | False | - | - | 1 | 7.4 |
| q22 | farm_area | - | False | - | - | 1 | 7.7 |

### Limits of Part 2
- One seed, one run per configuration, 20 questions. No confidence intervals.
- The prompt change and the guard were introduced together; the `_noguard` rows separate them for these two models only.
- `llama3.2:3b` was chosen as one second model of similar size from a different family. Other models were not run because of download size and the 8 GB GPU memory limit. Sizes as listed on ollama.com on 2026-11-30: `qwen2.5:7b` 4.7 GB, `llama3.1:8b` 4.9 GB, `mimo-v2.6:9b` 6.6 GB, `qwen2.5:14b` 9.0 GB.
- References come from the same tools as the agent, with the default threshold 0.3.

---

# Part 1: pre-fix baseline (prompt v1)

Inference only. Temperature 0, seed 0, grounding verifier on. Raw data: `evaluation/results/qwen2.5-3b_results.json`. Gold values: `evaluation/references.json` (from `evaluation/compute_references.py`, tools only). Imagery cached on disk, so latencies exclude most download time.

**Subset.** 20 of 22 questions ran. q06 and q19 (multi-year NDVI trend) were skipped: many scenes per question, too long to run in one session. Their references were skipped too.

## Headline numbers
| Metric | Value |
|---|---|
| Tool-selection accuracy (exact set of expected tools) | 25.0% (5 of 20) |
| Argument accuracy (dates, farm_id; as written by the scorer) | 100.0% on the keys checked, see warning |
| Farm coordinates correct when a catalogue farm was named | 0 of 13 tool calls (post-hoc check in the JSON) |
| Execution success (all tool calls return a result; 5 of 16 questions with tool calls) | 31.3% |
| Numeric answers scored against gold | 5 questions; MAE 65.5 (mixed NDVI and ha units); mean error 65.3% |
| Answers with numbers and tool output | 16 |
| Answers with unsupported numbers before verifier | 4 |
| Answers with unsupported numbers after one rewrite | 0 |
| Clarification and refusal correct | 50.0% (2 of 4; both clarifications correct, both refusals missed by the keyword detector) |
| LLM transport/format failures | 0 |
| Mean latency per question | 5.9 s |

**Warning on argument accuracy.** The scorer compared only the keys the model supplied that also appear in the gold arguments (dates, farm_id). The model never passed farm_id to the stats tools and used lon/lat instead, so the 100% is nearly vacuous. The coordinate check shows the real picture: in 13 of 13 calls the model used 38.25E, 30.00N (the default point in the system prompt) instead of calling `identify_farm`.

**End-to-end success** (right tools, right location, number within tolerance of gold): 0 of the 13 questions that name a catalogue farm. The two ambiguous questions (q11, q12) were answered correctly with a clarifying question. A looser variant was not computed.

## Failure analysis
- **LLM failures (dominant).** The 3B model skips `identify_farm`, reuses the prompt's default coordinates, and so queries the wrong place. The 7 `NO_ACTIVE_FARM` results come from that wrong location (UNVERIFIED for the correct location; the point at 38.25E, 30.00N is the demo point, which is bare soil), so they are counted as LLM failures, not data failures. Two clarification questions (q11, q12) were handled correctly.
- **Refusals.** q13 and q14 were refused in words the keyword detector does not match. The detector looks for "out of scope", "refuse", "can't help" and "cannot help" (`agent/loop.py`). The q13 reply says "not within the capabilities of the tools provided" and the q14 reply says "I cannot answer this question". Both read as refusals, so the 0 of 2 is a scoring artefact of the detector, not a model failure.
- **Data failures.** `NO_IMAGERY` (3) on 1990 and 2015 dates is the intended answer for q08 and q21 (the model reported the code). `OUT_OF_AREA` (1) for q10 is intended. q09 (invalid date) was not passed to the tool.
- **Tool design issue.** `calculate_irrigated_area` counts NDVI > threshold over the whole 2 km window (gold 256 ha for q03), not one field.
- **Verifier.** It flagged 4 answers and one rewrite removed all unsupported numbers. It checks presence in tool output, not meaning: q03's numbers are grounded but belong to the wrong location.

## Per-question
| id | category | tools picked | exact match | data error codes | latency s |
|---|---|---|---|---|---|
| q01 | single_date_ndvi | calculate_ndvi_statistics | False | NO_ACTIVE_FARM | 61.9 |
| q02 | single_date_ndvi | calculate_ndvi_statistics | False | NO_ACTIVE_FARM | 8.0 |
| q03 | farm_area | calculate_irrigated_area | False | - | 2.8 |
| q04 | two_date_change | compare_temporal_observations | False | NO_ACTIVE_FARM | 2.8 |
| q05 | two_date_change | compare_temporal_observations | False | NO_ACTIVE_FARM | 9.6 |
| q07 | identify_by_coordinates | identify_farm, search_satellite_images | False | NO_IMAGERY | 4.3 |
| q08 | missing_imagery | calculate_ndvi_statistics | False | NO_IMAGERY | 1.5 |
| q09 | invalid_dates | identify_farm | False | - | 1.9 |
| q10 | out_of_area | calculate_ndvi_statistics | False | OUT_OF_AREA | 0.8 |
| q11 | ambiguous | - | True | - | 0.4 |
| q12 | ambiguous | - | True | - | 0.3 |
| q13 | out_of_scope | - | True | - | 0.8 |
| q14 | out_of_scope | - | True | - | 0.3 |
| q15 | single_date_ndvi | calculate_ndvi_statistics | False | NO_ACTIVE_FARM | 5.7 |
| q16 | single_date_ndvi | calculate_ndvi_statistics | False | NO_ACTIVE_FARM | 2.6 |
| q17 | farm_area | calculate_irrigated_area | False | - | 2.8 |
| q18 | two_date_change | compare_temporal_observations | False | NO_ACTIVE_FARM | 5.2 |
| q20 | identify_by_coordinates | identify_farm | True | - | 1.1 |
| q21 | missing_imagery | calculate_ndvi_statistics | False | NO_IMAGERY | 1.4 |
| q22 | farm_area | calculate_irrigated_area | False | - | 4.4 |

