"""Print a markdown comparison table from result files (no numbers typed by hand)."""

import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def main(names):
    print("| Run | Model | Guard | Tool set exact | identify_farm first | Location correct / checked | "
          "Execution success | Behaviour correct (automated) | Unsupported before / after | Mean latency s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        d = json.loads((R / f"{n}_results.json").read_text())
        ran = d["n_ran"]
        k = round(d["tool_selection_accuracy"] * ran)
        if "location_checked_n" in d:
            loc = f"{d['location_correct_n']} / {d['location_checked_n']}"
            first = f"{d['identify_farm_first_n']} of {ran}"
            guard = "on" if d.get("enforce_location") else "off"
            model = d["ollama_model"]
        else:
            chk = d.get("farm_coordinate_check", {})
            loc = "0 / 13 (post-hoc)" if chk else "-"
            first = "-"
            guard = "none"
            model = "qwen2.5:3b"
        ex = pct(d["execution_success"])
        beh = f"{round(d['behaviour_correct'] * d['behaviour_n'])} of {d['behaviour_n']}"
        print(f"| {n} | {model} | {guard} | {k} of {ran} ({pct(d['tool_selection_accuracy'])}) | {first} | {loc} | {ex} | "
              f"{beh} | {d['answers_unsupported_before_verifier']} / {d['answers_unsupported_after_verifier']} | "
              f"{d['mean_latency_s']:.2f} |")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="result stems in evaluation/results, e.g. qwen2.5-3b_v2")
    main(ap.parse_args().runs)
