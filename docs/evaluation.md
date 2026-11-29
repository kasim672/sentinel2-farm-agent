# Evaluation: qwen2.5:3b through Ollama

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

