# Reproducibility

Facts below were recorded from commands run on the machine described in the first section. Commands are run from the repository root with `PYTHONPATH=.`.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060, 8188 MiB |
| RAM | 15 GB total, about 10 GB available during the runs |
| Python | 3.11 |
| Packages | pinned in `requirements.txt` (versions read from the working environment on 2026-11-01) |
| LLM runtime | Ollama; models `qwen2.5:3b` (1.9 GB) and `llama3.2:3b` (2.0 GB), sizes as listed on ollama.com on 2026-11-30 |
| Imagery | Sentinel-2 L2A from the Microsoft Planetary Computer STAC API, no account needed for reading signed assets |
| Cache | `data/cache/` (git-ignored, `.npy` windows) |

## Commands and measured results

| Step | Command | Result |
|---|---|---|
| Unit tests | `pytest -m "not integration"` | 41 passed, 3 deselected, 0.5 s (`docs/test_output.txt`) |
| Integration tests | `pytest -m integration` | 1 passed, 2 failed in 26.8 s on 2026-11-30 (see below) |
| Real NDVI check | `python scripts/verify_ndvi.py` | writes `docs/ndvi_verified.json` (two candidate farms, two dates) |
| Reference answers | `python evaluation/compute_references.py` | 62 s with a cold imagery cache, 20 questions |
| Benchmark, baseline (prompt v1) | `python evaluation/run_benchmark.py qwen2.5-3b` (earlier version of the runner) | sum of per-question latency 118.6 s (20 questions, warm cache) |
| Benchmark v2 | `python evaluation/run_benchmark.py qwen2.5-3b_v2 --model qwen2.5:3b --gpu-lock /tmp/s2_gpu.lock` | 219.5 s summed latency, 20 questions, model unloaded after each call (`OLLAMA_KEEP_ALIVE=0`), shared GPU |
| Benchmark v2, second model | `... llama3.2-3b_v2 --model llama3.2:3b` | 173.3 s summed latency |
| Summary table | `python evaluation/summarize.py <result stems>` | reads `evaluation/results/*_results.json` |
| Catalogue rebuild from STAC | `python scripts/build_farm_catalogue.py --out /tmp/c.geojson --compare data/farm_catalogue/aljawf_candidates_2023.geojson` | 13.0 s wall clock, 288 MB peak memory, 175 candidates, output identical to the committed file |
| Catalogue rebuild from an NDVI array | add `--ndvi-npz FILE` | 2 s, same 175 candidates |

## Integration test status

On 2026-11-30, `python -m pytest -q -m integration` gave 2 passed and 1 skipped in 35.3 s. The skipped test, `test_compare_temporal`, queries the demo point at 38.250 E, 30.000 N with `scope="farm"`; that point has no vegetated field (NDVI > 0.3) on one of the dates, so the test skips instead of failing. An earlier run of the same tests, before clear-sky scene selection, took 626 s on a slow connection and returned `ALL_CLOUDY` for two tests.

## Benchmark settings

- Backend: Ollama, temperature 0, seed 0, grounding verifier on, up to 6 tool steps per question.
- Questions: 22 in `evaluation/questions.yaml`. 20 were scored in the main runs. q06 and q19 (multi-year history) were run separately (`--only q06,q19`, files `*_v2_history_results.json`) and had no reference values at the time. References were computed afterwards with the monthly sampling rule of `summarize_farm_history` (see `docs/evaluation.md`).
- Reference values: `evaluation/references.json`, computed with the same tools by `evaluation/compute_references.py`. They are consistency references, not ground truth.
- Result files: `evaluation/results/qwen2.5-3b_results.json` (baseline), and `qwen2.5-3b_v2`, `qwen2.5-3b_v2_noguard`, `llama3.2-3b_v2`, `llama3.2-3b_v2_noguard` (after the fixes). The baseline file is not modified.
- Runner options: `--model`, `--temperature`, `--seed`, `--gpu-lock FILE` (exclusive `flock` held around the model calls of one question), `--stop-after HH:MM` (start no new question after that local time), `--no-location-guard`. The earlier fixed cut-off (22:12) was removed.
- Server for the v2 runs: `OLLAMA_KEEP_ALIVE=0`, so the model is reloaded for each call; this raises per-question latency relative to the baseline.
