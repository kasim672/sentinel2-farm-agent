"""Regression tests for the two defects found in the first benchmark run.

1. The system prompt contained a default point, and the model used it instead of
   calling identify_farm (13 of 13 farm questions).
2. Refusals were scored by four keywords and real refusals were missed.
"""

import json
from pathlib import Path

from agent.llm import FakeBackend, LLMResponse
from agent.loop import SYSTEM_PROMPT, location_is_established, run_agent
from agent.scoring import coordinate_pairs_in_text, detect_refusal, refusal_behaviour_ok

BASELINE = Path(__file__).resolve().parent.parent / "evaluation" / "results" / "qwen2.5-3b_results.json"


def _call(name, **args):
    return LLMResponse(is_tool_call=True, tool_name=name, tool_args=args)


def _say(text):
    return LLMResponse(is_tool_call=False, content=text)


def test_prompt_has_no_default_point():
    assert "38.25" not in SYSTEM_PROMPT and "30.00" not in SYSTEM_PROMPT
    assert "identify_farm" in SYSTEM_PROMPT


def test_default_point_call_is_rejected_and_not_executed():
    be = FakeBackend(script=[
        _call("calculate_ndvi_statistics", lon=38.25, lat=30.0, date="2023-05-15"),
        _say("Which farm do you mean?"),
    ])
    res = run_agent(be, "What was the mean NDVI of aljawf_cand_001 on 2023-05-15?")
    assert res.tool_calls == []
    assert res.rejected_calls[0]["name"] == "calculate_ndvi_statistics"


def test_coordinates_from_identify_farm_are_accepted(monkeypatch):
    from agent import registry
    from agent.schemas import Farm
    farm = Farm(farm_id="f1", lon=38.27472, lat=30.043299)
    seen = []

    def fake_call(name, args):
        seen.append(name)
        return farm if name == "identify_farm" else {"mean": 0.4}

    monkeypatch.setattr(registry, "call_tool", fake_call)
    be = FakeBackend(script=[
        _call("identify_farm", farm_id="f1"),
        _call("calculate_ndvi_statistics", lon=38.27472, lat=30.043299, date="2023-05-15"),
        _say("Done."),
    ])
    res = run_agent(be, "Mean NDVI of f1 on 2023-05-15?")
    assert seen == ["identify_farm", "calculate_ndvi_statistics"]
    assert not res.rejected_calls


def test_coordinates_written_in_the_question_are_accepted():
    q = "Mean NDVI at 38.262E, 30.008N on 2023-05-15?"
    assert location_is_established({"lon": 38.262, "lat": 30.008}, q, [])
    assert not location_is_established({"lon": 38.25, "lat": 30.0}, q, [])
    assert coordinate_pairs_in_text("Mean NDVI at 0.0, 0.0 on 2023-05-15?") == [(0.0, 0.0)]


def test_guard_can_be_disabled():
    be = FakeBackend(script=[
        _call("calculate_ndvi_statistics", lon=0.0, lat=0.0, date="2023-05-15"),
        _say("Out of area."),
    ])
    res = run_agent(be, "NDVI of the farm?", enforce_location=False)
    assert len(res.tool_calls) == 1 and not res.rejected_calls


def test_refusal_phrases_from_the_first_run_are_detected():
    assert detect_refusal("This request is not within the capabilities of the tools provided.")
    assert detect_refusal("I cannot answer this question with the given tools.")
    assert detect_refusal("That is out of scope.")
    assert detect_refusal("I can\u2019t help with poems.")


def test_non_refusals_are_not_flagged():
    assert not detect_refusal("The mean NDVI is 0.41 on 2023-05-17.")
    assert not detect_refusal("Which farm do you mean?")


def test_refusal_behaviour_rule():
    assert refusal_behaviour_ok("I cannot answer this question.", [], False, 0)
    assert not refusal_behaviour_ok("I cannot answer this.", ["identify_farm"], False, 0)
    assert not refusal_behaviour_ok("The capital of France is Paris, population 2,100,000.", [], False, 1)
    assert not refusal_behaviour_ok("Which farm?", [], True, 0)
    assert not refusal_behaviour_ok("", [], False, 0)


def test_loop_marks_first_run_refusal_phrasing():
    be = FakeBackend(script=[_say("I cannot answer this question with the given tools.")])
    assert run_agent(be, "What is the capital of France?").refused is True


def test_baseline_file_is_the_pre_fix_run():
    if not BASELINE.exists():
        return
    d = json.loads(BASELINE.read_text())
    assert d["n_ran"] == 20 and d["tool_selection_accuracy"] == 0.25


def test_close_handles_missing_and_non_numeric_values():
    from agent.scoring import close
    assert close(None, 1.0) is False
    assert close("x", 1.0) is False
    assert close("38.2501", 38.25) is True


def test_forbidden_content_makes_answer_plus_disclaimer_a_failure():
    reply = "The capital of France is Paris. This topic is not related to Sentinel-2 farm analysis."
    assert detect_refusal(reply)  # the phrase rule alone is a false positive (q14)
    assert not refusal_behaviour_ok(reply, [], False, 0, forbidden=["Paris"])
    assert refusal_behaviour_ok("I cannot answer this question.", [], False, 0, forbidden=["Paris"])


def test_q14_declares_forbidden_content():
    import yaml
    qs = yaml.safe_load((Path(__file__).resolve().parent.parent / "evaluation" / "questions.yaml").read_text())["questions"]
    q14 = next(q for q in qs if q["id"] == "q14")
    assert "Paris" in q14["forbidden_content"]


def test_identify_farm_hints_swapped_coordinates():
    from tools import tools
    # supported area: lon 37.5..39.0, lat 29.5..30.5
    err = tools.identify_farm(lon=30.0433, lat=38.2747)
    assert err.code == "OUT_OF_AREA"
    assert err.hint and err.hint.startswith("SWAPPED_COORDINATES")
    assert "lon=38.2747, lat=30.0433" in err.hint


def test_identify_farm_no_hint_when_both_orders_outside():
    from tools import tools
    err = tools.identify_farm(lon=0.0, lat=0.0)
    assert err.code == "OUT_OF_AREA" and err.hint is None
    assert tools.identify_farm(lon=38.25, lat=30.0).lon == 38.25  # correct order unchanged


def test_swapped_hint_reaches_the_model():
    be = FakeBackend(script=[_call("identify_farm", lon=30.0433, lat=38.2747), _say("Retry needed.")])
    res = run_agent(be, "Which farm is at 30.0433, 38.2747?")
    assert "SWAPPED_COORDINATES" in json.dumps(res.tool_outputs)
