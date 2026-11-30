"""Benchmark runner.

Runs each question through the agent (real LLM backend) and scores:
tool-selection accuracy, argument accuracy, execution success, numeric MAE and
% error, unsupported-answer rate, and end-to-end success. Keeps LLM
tool-calling failures separate from data/numeric failures.

If no LLM backend is reachable, it writes an explicit BLOCKED summary and does
NOT fabricate any model scores.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from agent import loop  # noqa: E402
from agent.llm import build_backend  # noqa: E402
from agent.scoring import close, refusal_behaviour_ok  # noqa: E402

Q = ROOT / "evaluation" / "questions.yaml"
RESULTS_DIR = ROOT / "evaluation" / "results"


def _backend_reachable(backend) -> tuple[bool, str]:
    try:
        from agent.llm import OllamaBackend
        if isinstance(backend, OllamaBackend):
            import requests
            r = requests.get(f"{backend.host}/api/tags", timeout=3)
            return (r.status_code == 200), f"ollama status {r.status_code}"
        return True, "assumed reachable"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


@contextlib.contextmanager
def _gpu_lock(path):
    """Hold an exclusive flock on `path` for one question's model calls."""
    if not path:
        yield
        return
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _location_check(item, res):
    """For questions that name a catalogue farm: were the data calls made at its coordinates?"""
    from tools import tools as _t
    gold = item.get("gold_args", {})
    if "farm_id" not in gold:
        return None
    f = _t.identify_farm(farm_id=gold["farm_id"])
    if not hasattr(f, "lon"):
        return None
    calls = [r for r in res.tool_calls if r.name != "identify_farm"]
    if not calls:
        return None
    return all(close(r.arguments.get("lon"), f.lon) and close(r.arguments.get("lat"), f.lat)
               for r in calls)


def run(model_name, model=None, temperature=0.0, seed=0, gpu_lock=None, stop_after=None,
        enforce_location=True, tag=None, skip=None):
    cfg = yaml.safe_load((ROOT / "configs" / "llm.yaml").read_text())
    if model:
        cfg["model"] = model
    cfg["temperature"], cfg["seed"] = temperature, seed
    backend = build_backend(cfg)
    ok, why = _backend_reachable(backend)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not ok:
        summary = {
            "model": model_name,
            "status": "BLOCKED",
            "reason": f"LLM backend not reachable: {why}",
            "note": "No model scores produced. Tools/references verified separately.",
        }
        out = RESULTS_DIR / f"{model_name}_results.json"
        out.write_text(json.dumps(summary, indent=2))
        print(f"BLOCKED: {why}. wrote {out}")
        return summary

    import re, time, datetime
    from agent.verifier import extract_answer_numbers
    qs = yaml.safe_load(Q.read_text())["questions"]
    refs = json.loads((ROOT / "evaluation" / "references.json").read_text())
    skip = set(SKIP if skip is None else skip)
    deadline = None
    if stop_after:
        hh, mm = (int(x) for x in stop_after.split(":"))
        deadline = datetime.datetime.now().replace(hour=hh, minute=mm, second=0)
    rows = []
    for item in qs:
        qid = item["id"]
        if qid in skip:
            rows.append({"id": qid, "status": "SKIPPED", "reason": "multi-year history (many scenes) too slow for the time budget"})
            continue
        if deadline and datetime.datetime.now() >= deadline:
            rows.append({"id": qid, "status": "SKIPPED", "reason": f"not started: past the {stop_after} cut-off"})
            continue
        with _gpu_lock(gpu_lock):
            t0 = time.time()
            res = loop.run_agent(backend, item["question"], verify=True,
                                 enforce_location=enforce_location)
            dt = time.time() - t0
        picked = [r.name for r in res.tool_calls]
        expected = item.get("expected_tools", [])
        tool_match = set(picked) == set(expected) if expected else (not picked)
        gold = item.get("gold_args", {})
        arg_ok = None
        if expected:
            arg_ok = True
            for rec in res.tool_calls:
                a = rec.arguments
                for k in ("farm_id", "date", "date_a", "date_b", "start_date", "end_date"):
                    if k in gold and k in a and str(a[k]) != str(gold[k]):
                        arg_ok = False
                for k in ("lon", "lat"):
                    if k in gold and k in a:
                        try:
                            if abs(float(a[k]) - float(gold[k])) > 0.01:
                                arg_ok = False
                        except (TypeError, ValueError):
                            arg_ok = False
        # numeric error against tool-only reference
        ref = refs.get(qid, {}).get("reference", {})
        rr = (ref or {}).get("result") or {}
        gold_val = None
        for key in ("mean", "irrigated_area_ha", "delta_mean"):
            if key in rr:
                gold_val = rr[key]; break
        near = None
        if gold_val is not None:
            nums = [v for _, v in extract_answer_numbers(res.answer)]
            if nums:
                near = min(nums, key=lambda v: abs(v - gold_val))
        exec_ok = [r.ok for r in res.tool_calls]
        data_errors = [r.error_code for r in res.tool_calls if not r.ok]
        beh = item.get("expected_behaviour")
        beh_ok = None
        if beh == "ask":
            beh_ok = res.asked_clarification and not picked
        elif beh == "refuse":
            n_nums = len(extract_answer_numbers(res.answer))
            beh_ok = refusal_behaviour_ok(res.answer, picked, res.asked_clarification, n_nums,
                                         item.get("forbidden_content"))
        v = res.verifier
        rows.append({
            "id": qid, "category": item["category"], "status": "RAN", "latency_s": round(dt, 1),
            "picked_tools": picked, "expected_tools": expected, "tool_match": tool_match,
            "args_ok": arg_ok, "tool_calls": [r.__dict__ for r in res.tool_calls],
            "all_tools_executed_ok": all(exec_ok) if exec_ok else None,
            "data_error_codes": data_errors, "expected_error": item.get("expected_error"),
            "gold_value": gold_val, "answer_nearest_number": near,
            "abs_error": None if (near is None or gold_val is None) else abs(near - gold_val),
            "tolerance": item.get("tolerance"),
            "behaviour_expected": beh, "behaviour_ok": beh_ok,
            "location_correct": _location_check(item, res),
            "rejected_calls": res.rejected_calls,
            "verifier": v, "llm_error": res.llm_error, "answer": res.answer,
        })
    ran = [r for r in rows if r.get("status") == "RAN"]
    tool_q = [r for r in ran if r["expected_tools"]]
    num = [r for r in ran if r["abs_error"] is not None]
    ver = [r["verifier"] for r in ran if r["verifier"]]
    def rate(xs): return (sum(xs) / len(xs)) if xs else None
    summary = {
        "model": model_name, "ollama_model": cfg["model"], "status": "RAN",
        "temperature": temperature, "seed": seed, "enforce_location": enforce_location,
        "prompt": "v2 (no default point; identify_farm rule)",
        "n_questions_total": len(qs), "n_ran": len(ran),
        "skipped": [{"id": r["id"], "reason": r["reason"]} for r in rows if r.get("status") == "SKIPPED"],
        "llm_failures": sum(1 for r in ran if r["llm_error"]),
        "tool_selection_accuracy": rate([r["tool_match"] for r in ran]),
        "argument_accuracy": rate([r["args_ok"] for r in tool_q]),
        "execution_success": rate([r["all_tools_executed_ok"] for r in tool_q if r["picked_tools"]]),
        "data_failures_by_code": {c: sum(c in r["data_error_codes"] for r in ran) for c in {c for r in ran for c in r["data_error_codes"]}},
        "numeric_n": len(num),
        "mae": rate([r["abs_error"] for r in num]),
        "pct_error": rate([r["abs_error"] / abs(r["gold_value"]) * 100 for r in num if r["gold_value"]]),
        "answers_with_numbers": len(ver),
        "answers_unsupported_before_verifier": sum(1 for x in ver if not x["before"]["ok"]),
        "answers_unsupported_after_verifier": sum(1 for x in ver if (x["after"] or x["before"])["ok"] is False),
        "rewrites_requested": sum(1 for x in ver if x["rewrite_requested"]),
        "behaviour_correct": rate([r["behaviour_ok"] for r in ran if r["behaviour_ok"] is not None]),
        "behaviour_n": sum(1 for r in ran if r["behaviour_ok"] is not None),
        "mean_latency_s": rate([r["latency_s"] for r in ran]),
        "latency_s_without_first": rate([r["latency_s"] for r in ran[1:]]),
        "location_checked_n": sum(1 for r in ran if r["location_correct"] is not None),
        "location_correct_n": sum(1 for r in ran if r["location_correct"]),
        "questions_with_rejected_calls": sum(1 for r in ran if r["rejected_calls"]),
        "identify_farm_first_n": sum(1 for r in ran if r["picked_tools"][:1] == ["identify_farm"]),
        "rows": rows,
    }
    out = RESULTS_DIR / f"{model_name}_results.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {out}")
    return summary


SKIP = ["q06", "q19"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="qwen2.5-3b_v2", help="result file stem")
    ap.add_argument("--model", help="Ollama model tag (default: configs/llm.yaml)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-lock", help="lock file; held around each question's model calls")
    ap.add_argument("--stop-after", help="HH:MM; start no new question after this local time")
    ap.add_argument("--no-location-guard", action="store_true")
    ap.add_argument("--only", help="comma-separated question ids; all others are skipped")
    a = ap.parse_args()
    skip = None
    if a.only:
        keep = set(a.only.split(","))
        skip = [q["id"] for q in yaml.safe_load(Q.read_text())["questions"] if q["id"] not in keep]
    run(a.name, a.model, a.temperature, a.seed, a.gpu_lock, a.stop_after,
        not a.no_location_guard, skip=skip)
