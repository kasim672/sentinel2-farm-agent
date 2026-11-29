"""Tool-calling agent loop.

The LLM selects tools and arguments; it never computes numbers. After each
tool runs, its structured result is fed back. The final natural-language
answer must be grounded only in tool outputs and must cite provenance.

The loop also records a transcript of every tool call for the UI / evaluation
and separates *LLM tool-calling* failures from *data/numeric* failures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from agent import registry
from agent.llm import LLMBackend, LLMResponse
from agent.schemas import ToolError
from agent.verifier import verify_numbers

SYSTEM_PROMPT = (
    "You are a farm remote-sensing assistant. Answer quantitative, temporal "
    "questions about Sentinel-2 imagery of farms by calling the provided tools. "
    "Rules: (1) Never invent numbers; every numeric claim must come from a tool "
    "result. (2) Always report provenance (STAC item ids, acquisition dates, "
    "valid-pixel fraction, CRS) returned by the tools. (3) If a question is "
    "ambiguous (e.g. missing farm or date), ask one concise clarifying question "
    "instead of guessing. (4) If a question is out of scope (not about "
    "Sentinel-2 farm NDVI/area/change for the supported area), refuse briefly. "
    "The supported demo area is Al Jawf center pivots near 30.00N, 38.25E."
)


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    ok: bool
    error_code: str | None
    result_summary: str


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)
    llm_error: str | None = None
    backend: str = "unknown"
    asked_clarification: bool = False
    refused: bool = False
    tool_outputs: list = field(default_factory=list)
    verifier: dict | None = None  # before/after record


def _to_jsonable(obj: Any):
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items() if not _is_array(v)}
    return obj


def _is_array(v):
    try:
        import numpy as np

        return isinstance(v, np.ndarray)
    except Exception:
        return False


def _collect_provenance(result) -> list[dict]:
    provs = []
    if isinstance(result, BaseModel):
        d = result.model_dump()
        for k, v in d.items():
            if "provenance" in k and isinstance(v, dict):
                provs.append(v)
    elif isinstance(result, dict) and "provenance" in result:
        p = result["provenance"]
        provs.append(p.model_dump() if isinstance(p, BaseModel) else p)
    return provs


def run_agent(backend: LLMBackend, question: str, max_steps: int = 6,
              verify: bool = True) -> AgentResult:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tools = registry.openai_tool_schema()
    result = AgentResult(answer="", backend=backend.name)

    for _ in range(max_steps):
        try:
            resp: LLMResponse = backend.chat(messages, tools)
        except Exception as exc:  # LLM / transport failure (kept separate)
            result.llm_error = f"LLM backend error: {exc}"
            result.answer = "(no answer: LLM backend failure)"
            return result
        result.backend = resp.backend

        if not resp.is_tool_call:
            content = (resp.content or "").strip()
            result.answer = content
            if verify and result.tool_outputs:
                chk = verify_numbers(content, result.tool_outputs)
                rec = {"before": chk, "rewrite_requested": False, "after": None,
                       "answer_before": content}
                if not chk["ok"]:
                    rec["rewrite_requested"] = True
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": (
                        "These numbers do not appear in the tool results: "
                        + ", ".join(chk["unsupported"])
                        + ". Rewrite the answer using only numbers from the tool results.")})
                    try:
                        r2 = backend.chat(messages, tools)
                        c2 = (r2.content or "").strip()
                        if c2 and not r2.is_tool_call:
                            content = c2
                            result.answer = c2
                    except Exception as exc:  # noqa: BLE001
                        rec["rewrite_error"] = str(exc)
                    rec["after"] = verify_numbers(content, result.tool_outputs)
                result.verifier = rec
            lc = content.lower()
            if "?" in content and any(
                w in lc for w in ("which", "clarif", "specify", "do you mean")
            ):
                result.asked_clarification = True
            if any(w in lc for w in ("out of scope", "refuse", "can't help", "cannot help")):
                result.refused = True
            return result

        name = resp.tool_name
        args = resp.tool_args or {}
        try:
            tool_out = registry.call_tool(name, args)
        except Exception as exc:  # bad tool name / bad args from the LLM
            rec = ToolCallRecord(name, args, False, "BAD_CALL", str(exc))
            result.tool_calls.append(rec)
            messages.append({"role": "tool", "name": name,
                             "content": json.dumps({"error": str(exc)})})
            continue

        if isinstance(tool_out, ToolError):
            rec = ToolCallRecord(name, args, False, tool_out.code, tool_out.message)
        else:
            result.provenance.extend(_collect_provenance(tool_out))
            rec = ToolCallRecord(name, args, True, None, "ok")
        result.tool_calls.append(rec)
        result.tool_outputs.append(_to_jsonable(tool_out))
        messages.append(
            {"role": "tool", "name": name,
             "content": json.dumps(_to_jsonable(tool_out))}
        )

    result.answer = "(no final answer: step limit reached)"
    return result
