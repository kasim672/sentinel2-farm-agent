# Documentation index

- [architecture.md](architecture.md): agent loop, tool contract, provenance model and grounding verifier.
- [evaluation.md](evaluation.md): question set, scoring rules, per-question results before and after the fixes, manual review, the monthly scene-sampling rule of `summarize_farm_history` and the q06 and q19 references.
- [reproducibility.md](reproducibility.md): environment, commands, measured run times and known test failures.
- [related_work.md](related_work.md): prior work on tool-using agents and Sentinel-2 processing details used here.
- [references.bib](references.bib): BibTeX entries for the works cited in the README and these documents.
- [ndvi_verified.json](ndvi_verified.json): tool-computed NDVI for two candidate farms, written by `scripts/verify_ndvi.py`.
- [test_output.txt](test_output.txt): output of the unit test run (`python -m pytest -q -p no:cacheprovider -m "not integration"`).
