"""Re-score the refusal and clarification answers stored in a result file.

The input file is not modified. Output: <stem>_rescored_refusals.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.scoring import refusal_behaviour_ok  # noqa: E402
from agent.verifier import extract_answer_numbers  # noqa: E402


def rescore(path: Path) -> dict:
    import yaml
    forb = {q["id"]: q.get("forbidden_content") for q in
            yaml.safe_load((ROOT / "evaluation" / "questions.yaml").read_text())["questions"]}
    data = json.loads(path.read_text())
    out = []
    for r in data["rows"]:
        if r.get("behaviour_expected") != "refuse" or r.get("status") != "RAN":
            continue
        n = len(extract_answer_numbers(r["answer"]))
        out.append({"id": r["id"], "answer": r["answer"], "picked_tools": r["picked_tools"],
                    "old_behaviour_ok": r["behaviour_ok"],
                    "new_behaviour_ok": refusal_behaviour_ok(r["answer"], r["picked_tools"], False, n, forb.get(r["id"]))})
    return {"source": path.name, "rows": out}


if __name__ == "__main__":
    p = Path(sys.argv[1])
    res = rescore(p)
    dst = p.with_name(p.stem.replace("_results", "") + "_rescored_refusals.json")
    dst.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
