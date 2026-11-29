# Reproducibility

Facts below were recorded from commands run on the machine described in the first section. Commands are run from the repository root with `PYTHONPATH=.`.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060, 8188 MiB |
| RAM | 15 GB total, about 10 GB available during the runs |
| Python | 3.11 |
| Packages | pinned in `requirements.txt` (versions read from the working environment on 2026-11-01) |
| LLM runtime | Ollama, model `qwen2.5:3b` (1.9 GB download, checked on ollama.com on 2026-11-30) |
| Imagery | Sentinel-2 L2A from the Microsoft Planetary Computer STAC API, no account needed for reading signed assets |
| Cache | `data/cache/` (git-ignored, `.npy` windows) |

## Commands and measured results

| Step | Command | Result |
|---|---|---|
| Unit tests | `pytest -m "not integration"` | 30 passed, 3 deselected, 0.36 s (`docs/test_output.txt`) |
| Integration tests | `pytest -m integration` | 1 passed, 2 failed in 26.8 s on 2026-11-30 (see below) |
| Real NDVI check | `python scripts/verify_ndvi.py` | writes `docs/ndvi_verified.json` (two candidate farms, two dates) |
| Reference answers | `python evaluation/compute_references.py` | 62 s with a cold imagery cache, 20 questions |
| Benchmark | `python evaluation/run_benchmark.py qwen2.5-3b` | sum of per-question latency 118.6 s (20 questions, warm cache) |
| Catalogue rebuild from STAC | `python scripts/build_farm_catalogue.py --out /tmp/c.geojson --compare data/farm_catalogue/aljawf_candidates_2023.geojson` | 13.0 s wall clock, 288 MB peak memory, 175 candidates, output identical to the committed file |
| Catalogue rebuild from an NDVI array | add `--ndvi-npz FILE` | 2 s, same 175 candidates |

## Integration test status

Two of the three integration tests (`test_ndvi_statistics_two_dates`, `test_compare_temporal`) fail. They query the demo point at 38.250 E, 30.000 N with the default `scope="farm"`. That point is bare soil on both dates, so the tool returns `NO_ACTIVE_FARM`, which is the intended behaviour since the farm-scope change. The tests were written before that change and have not been updated. The search test passes. An earlier run of the same tests, before clear-sky scene selection, took 626 s on a slow connection and returned `ALL_CLOUDY` for two tests.

## Benchmark settings

- Backend: Ollama, temperature 0, seed 0, grounding verifier on, up to 6 tool steps per question.
- Questions: 22 in `evaluation/questions.yaml`. q06 and q19 (multi-year history) were not run because of run time, so 20 were scored.
- Reference values: `evaluation/references.json`, computed with the same tools by `evaluation/compute_references.py`. They are consistency references, not ground truth.
- Result file: `evaluation/results/qwen2.5-3b_results.json`.
- `evaluation/run_benchmark.py` contains a fixed wall-clock cut-off (`DEADLINE = (22, 12)`, local time). A run started so that it passes 22:12 marks the remaining questions as skipped. Remove or parameterise it before repeating the benchmark.

## Version control

The repository was published to GitHub on 2026-11-01. Large caches, checkpoints, logs and raster files are excluded by `.gitignore`. No file over 20 MB is tracked.
