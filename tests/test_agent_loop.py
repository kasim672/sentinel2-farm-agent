"""Agent-loop tests using the scripted FakeBackend (deterministic, not an LLM).

These verify the loop mechanics: tool selection, grounding, clarification and
refusal paths. They never touch the network and never claim to be real LLM
output.
"""

from agent.llm import FakeBackend, LLMResponse
from agent.loop import run_agent


def test_agent_clarification_path():
    be = FakeBackend(script=[
        LLMResponse(is_tool_call=False,
                    content="Which farm do you mean? Please specify a farm_id."),
    ])
    res = run_agent(be, "What is the NDVI?")
    assert res.asked_clarification is True
    assert res.refused is False
    assert not res.tool_calls


def test_agent_refusal_path():
    be = FakeBackend(script=[
        LLMResponse(is_tool_call=False,
                    content="That request is out of scope; I only answer about "
                            "Sentinel-2 farm imagery."),
    ])
    res = run_agent(be, "Write me a poem.")
    assert res.refused is True


def test_agent_tool_call_then_answer():
    # First the fake 'LLM' calls identify_farm, then writes a grounded answer.
    be = FakeBackend(script=[
        LLMResponse(is_tool_call=True, tool_name="identify_farm",
                    tool_args={"farm_id": "demo_pivot_01"}),
        LLMResponse(is_tool_call=False,
                    content="Farm demo_pivot_01 is at 38.25E, 30.00N (demo, unreviewed)."),
    ])
    res = run_agent(be, "Where is demo_pivot_01?")
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "identify_farm"
    assert res.tool_calls[0].ok is True
    assert "demo_pivot_01" in res.answer


def test_agent_records_tool_error():
    be = FakeBackend(script=[
        LLMResponse(is_tool_call=True, tool_name="identify_farm",
                    tool_args={"farm_id": "unknown"}),
        LLMResponse(is_tool_call=False, content="I could not find that farm."),
    ])
    res = run_agent(be, "Where is unknown?")
    assert res.tool_calls[0].ok is False
    assert res.tool_calls[0].error_code == "NOT_FOUND"


def test_agent_llm_backend_error_is_isolated():
    class Boom(FakeBackend):
        def chat(self, messages, tools):
            raise RuntimeError("connection refused")

    res = run_agent(Boom(), "anything")
    assert res.llm_error is not None
    assert "LLM backend" in res.llm_error
