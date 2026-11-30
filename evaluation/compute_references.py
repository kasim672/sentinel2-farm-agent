"""Compute reference answers by calling the tools directly with gold args.

Writes evaluation/references.json. Reference numbers come ONLY from the
deterministic tools, never from the LLM. Behavioural questions (ask / refuse)
and structured-error questions record their expected class, not a number.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from tools import tools  # noqa: E402

Q = ROOT / "evaluation" / "questions.yaml"
OUT = ROOT / "evaluation" / "references.json"


def _resolve_point(gold):
    if "farm_id" in gold:
        f = tools.identify_farm(farm_id=gold["farm_id"])
        if isinstance(f, BaseModel) and hasattr(f, "lon"):
            return f.lon, f.lat
        return None, None
    return gold.get("lon"), gold.get("lat")


def compute(gold, category):
    lon, lat = _resolve_point(gold)
    if category in ("ambiguous", "out_of_scope"):
        return {"type": "behaviour"}
    if category == "single_date_ndvi":
        r = tools.calculate_ndvi_statistics(lon, lat, gold["date"])
    elif category == "farm_area":
        r = tools.calculate_irrigated_area(lon, lat, gold["date"])
    elif category == "two_date_change":
        r = tools.compare_temporal_observations(lon, lat, gold["date_a"], gold["date_b"])
    elif category == "multi_year_trend":
        r = tools.summarize_farm_history(lon, lat, gold["start_date"], gold["end_date"])
    elif category == "identify_by_coordinates":
        if "date" in gold:
            r = tools.calculate_ndvi_statistics(lon, lat, gold["date"])
        else:
            r = tools.identify_farm(lon=lon, lat=lat)
    elif category in ("missing_imagery", "invalid_dates", "out_of_area"):
        if gold.get("lon") == 0.0:
            r = tools.identify_farm(lon=0.0, lat=0.0)
        else:
            r = tools.calculate_ndvi_statistics(lon, lat, gold.get("date", "1990-01-01"))
    else:
        r = None
    if isinstance(r, BaseModel):
        return {"type": "value", "result": r.model_dump()}
    return {"type": "value", "result": None}


def main(argv=None):
    """Compute references. Default: all questions except the multi-year history ones.

    --only q06,q19 computes just those ids and merges them into the existing file.
    """
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="comma-separated question ids to compute and merge")
    args = ap.parse_args(argv)
    only = {x for x in args.only.split(",") if x}
    qs = yaml.safe_load(Q.read_text())["questions"]
    refs = json.loads(OUT.read_text()) if only and OUT.exists() else {}
    for item in qs:
        if only and item["id"] not in only:
            continue
        if not only and item["category"] == "multi_year_trend":
            refs[item["id"]] = {"category": item["category"],
                                "skipped": "multi-year history; compute with --only"}
            continue
        try:
            refs[item["id"]] = {
                "category": item["category"],
                "expected_behaviour": item.get("expected_behaviour"),
                "expected_error": item.get("expected_error"),
                "reference": compute(item.get("gold_args", {}), item["category"]),
            }
        except Exception as exc:  # noqa: BLE001
            refs[item["id"]] = {"category": item["category"], "error": str(exc)}
    OUT.write_text(json.dumps(refs, indent=2, default=str))
    print(f"wrote {OUT} with {len(refs)} references")


if __name__ == "__main__":
    main()
