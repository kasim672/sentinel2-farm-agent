"""LLM backends.

A :class:`LLMBackend` exposes a single ``chat(messages, tools)`` method
returning either a tool call request or a final text answer. Three
implementations:

* :class:`OllamaBackend` - local Ollama server (OpenAI-ish /api/chat).
* :class:`OpenAICompatBackend` - any OpenAI-compatible /v1/chat/completions.
* :class:`FakeBackend` - scripted, deterministic; for tests ONLY. Output from
  the fake backend must NEVER be presented as real LLM results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LLMResponse:
    """Normalised backend response."""

    is_tool_call: bool
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    content: Optional[str] = None
    raw: Any = None
    backend: str = "unknown"


class LLMBackend:
    name = "base"

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        raise NotImplementedError


class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, model: str = "qwen2.5:3b", host: str = "http://127.0.0.1:11434",
                 temperature: float = 0.0, seed: int = 0):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.seed = seed

    def chat(self, messages, tools):
        import requests

        resp = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": messages, "tools": tools, "stream": False,
                  "options": {"temperature": self.temperature, "seed": self.seed}},
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message", {})
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            fn = tool_calls[0]["function"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            return LLMResponse(
                is_tool_call=True, tool_name=fn["name"], tool_args=args,
                raw=data, backend=f"ollama:{self.model}",
            )
        return LLMResponse(
            is_tool_call=False, content=msg.get("content", ""), raw=data,
            backend=f"ollama:{self.model}",
        )


class OpenAICompatBackend(LLMBackend):
    name = "openai"

    def __init__(self, model: str, base_url: str, api_key: str = "none"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def chat(self, messages, tools):
        from openai import OpenAI

        client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice="auto",
        )
        choice = resp.choices[0].message
        if choice.tool_calls:
            tc = choice.tool_calls[0]
            return LLMResponse(
                is_tool_call=True, tool_name=tc.function.name,
                tool_args=json.loads(tc.function.arguments), raw=resp,
                backend=f"openai:{self.model}",
            )
        return LLMResponse(
            is_tool_call=False, content=choice.content, raw=resp,
            backend=f"openai:{self.model}",
        )


@dataclass
class FakeBackend(LLMBackend):
    """Scripted backend for deterministic tests. NOT a real LLM."""

    name: str = "fake"
    script: list[LLMResponse] = field(default_factory=list)
    _i: int = 0

    def chat(self, messages, tools):
        if self._i >= len(self.script):
            raise RuntimeError("FakeBackend script exhausted")
        r = self.script[self._i]
        self._i += 1
        r.backend = "fake"
        return r


def build_backend(cfg: dict) -> LLMBackend:
    """Factory from a configs/llm.yaml-style dict."""
    provider = cfg.get("provider", "ollama")
    if provider == "ollama":
        return OllamaBackend(model=cfg.get("model", "qwen2.5:3b"),
                             host=cfg.get("host", "http://127.0.0.1:11434"),
                             temperature=cfg.get("temperature", 0.0),
                             seed=cfg.get("seed", 0))
    if provider == "openai":
        return OpenAICompatBackend(
            model=cfg["model"], base_url=cfg["base_url"],
            api_key=cfg.get("api_key", "none"),
        )
    raise ValueError(f"unknown provider: {provider}")
