"""Re-score the saved q06 and q19 runs from their stored outputs (no LLM calls).

Inputs are not modified. Output: evaluation/results/history_q06_q19_rescore.json.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.verifier import extract_answer_numbers  # noqa: E402

RES = ROOT / "evaluation" / "results"
RUNS = ("qwen2.5-3b_v2_history", "llama3.2-3b_v2_history")
IDS = ("q06", "q19")


def rescore() -> dict:
    refs = json.loads((ROOT / "evaluation" / "references.json").read_text())
    rows = []
    for run in RUNS:
        data = json.loads((RES / f"{run}_results.json").read_text())
        for r in data["rows"]:
            if r["id"] not in IDS:
                continue
            ref = refs.get(r["id"], {})
            has_ref = "reference" in ref
            nums = extract_answer_numbers(r["answer"] or "")
            rows.append({
                "run": run, "id": r["id"], "status": r["status"],
                "picked_tools": r["picked_tools"],
                "summarize_farm_history_executed": "summarize_farm_history" in r["picked_tools"],
                "rejected_calls": len(r.get("rejected_calls") or []),
                "numbers_in_answer": len(nums),
                "reference_available": has_ref,
                "abs_error": None,
                "note": "no numeric answer; error undefined" if not nums else
                        ("reference missing" if not has_ref else "score with run_benchmark scoring"),
            })
    return {"reference_status": {i: ("computed" if "reference" in refs.get(i, {}) else
                                     refs.get(i, {}).get("skipped", "missing")) for i in IDS},
            "rows": rows}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    out = rescore()
    dst = RES / "history_q06_q19_rescore.json"
    dst.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
