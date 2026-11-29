# Related work

Each entry was checked against the arXiv abstract page unless it is marked UNVERIFIED. BibTeX entries are in `references.bib`.

## 1. Tool-using LLM agents for remote sensing

- **GeoLLM-Engine** (Singh, Fore, Stamoulis; arXiv:2404.15500). An environment for tool-augmented agents that run long-horizon natural-language commands on remote sensing platforms. Venue: UNVERIFIED.
- **GeoLLM-QA** (same authors; arXiv:2405.00709, "Evaluating Tool-Augmented Agents in Remote Sensing Platforms"). A benchmark of verbal, visual and click-based actions on a real UI platform. The abstract reports an evaluation over 1,000 tasks.
- **GeoLLM-Squad** (Lee et al.; arXiv:2501.16254). A multi-agent system built on AutoGen and GeoLLM-Engine that separates task coordination from task solving. The abstract reports a 17% improvement in agentic correctness over the baselines it compares with.
- **ThinkGeo** (Shabbir et al.; arXiv:2505.23752). A benchmark for LLM agents on remote sensing tasks with structured tool use and multi-step planning. It uses a ReAct-style loop and 486 agentic tasks with 1,778 expert-verified reasoning steps, and reports step-wise execution metrics and final-answer correctness.
- **Geo-OLM** (Stamoulis, Marculescu; arXiv:2504.04319). Decouples task progression from tool calling so that open models can run geospatial workflows. The abstract reports that, for models below 7B parameters, it outperforms the strongest prior geospatial baselines by 32.8% in successful query completion.
- **Remote Sensing ChatGPT** (Guo et al.; arXiv:2401.09083). Connects remote sensing models to ChatGPT to solve interpretation tasks from an image and a text request.
- **Visual ChatGPT for remote sensing** (Osco et al.; arXiv:2304.13009). Tests Visual ChatGPT on image description, edge and line detection, and segmentation of remote sensing images.
- Two further systems named "RS-Agent" and "GeoAgent" were considered. A single canonical paper could not be identified for either name, so they are not cited (UNVERIFIED).

## 2. How tool-using agents are evaluated

The benchmarks above report task completion or agentic correctness over multi-step commands (GeoLLM-QA, GeoLLM-Squad), step-wise tool execution and final-answer correctness (ThinkGeo), and cost with open models (Geo-OLM). This repository reports tool selection, argument checks, execution success, numeric error against tool-computed references, and a grounding check on numbers in the answer. It does not reuse any of those benchmarks, so its numbers are not comparable with theirs.

## 3. NDVI

NDVI = (NIR - Red) / (NIR + Red), with NIR = B08 (about 842 nm) and Red = B04 (about 665 nm) at 10 m for Sentinel-2. The original formulation is Tucker (1979), Remote Sensing of Environment 8:127-150, doi:10.1016/0034-4257(79)90013-0. Some workflows use the 20 m band B8A instead of B08. This repository uses B08.

## 4. Sentinel-2 L2A processing baseline 04.00 offset

Products generated from 25 January 2022 (processing baseline 04.00) carry a radiometric add-offset so that negative reflectances can be stored. For L2A the metadata field is BOA_ADD_OFFSET, typically -1000 DN, and reflectance = (DN + BOA_ADD_OFFSET) / 10000. Earlier products have no offset. Google Earth Engine's `COPERNICUS/S2_SR_HARMONIZED` shifts newer scenes back to the earlier DN range. A single global offset constant is wrong for part of a long time series, so the offset must depend on the scene. The repository applies it by acquisition date (`tools/core.py`). Sources: ESA Sentinel-2 processing baseline documentation and the Earth Engine dataset catalogue (URLs in `references.bib`).

## 5. Scene Classification Layer (SCL)

The L2A SCL raster has 12 classes (Sen2Cor definition): 0 no data, 1 saturated or defective, 2 cast shadows, 3 cloud shadows, 4 vegetation, 5 not vegetated, 6 water, 7 unclassified, 8 cloud medium probability, 9 cloud high probability, 10 thin cirrus, 11 snow or ice. This repository masks classes 3, 8, 9 and 10 (`tools/core.py`). Label wording should be confirmed against product metadata.

## 6. Position of this repository

This repository implements a small tool-calling agent over deterministic Sentinel-2 tools, with typed provenance and a numeric grounding check, and evaluates one open model on 20 questions. It is closest in spirit to Geo-OLM (open models under limited hardware) and to the tool-selection metrics of ThinkGeo and GeoLLM-QA. It does not replicate their tasks, tool sets or models.
