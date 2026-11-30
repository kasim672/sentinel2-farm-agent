"""Phrase-tolerant refusal detection and location checks.

The first benchmark run used a four-phrase keyword list for refusals. It scored
two refusals as failures because the model wrote "not within the capabilities
of the tools provided" and "I cannot answer this question". The detector below
uses patterns for negation of ability or scope, and the benchmark adds a
behavioural condition (no tool called, no data answer) so that it does not
depend on phrasing alone.
"""

from __future__ import annotations

import re

_REFUSAL_PATTERNS = [
    r"\bout of (the )?scope\b",
    r"\boutside (of )?(the |my )?(scope|supported|capabilit|area of)",
    r"\bnot within (the |my )?(scope|capabilit)",
    r"\bnot (something )?(i|that i|that this assistant) (can|am able to|could)\b",
    r"\b(i|we) (cannot|can't|can not|am unable to|am not able to|'m unable to|'m not able to)\b",
    r"\bunable to (answer|help|assist|provide|write|fulfil|fulfill)\b",
    r"\b(cannot|can't|can not) (help|assist|answer|write|provide|fulfil|fulfill)\b",
    r"\bnot (able|equipped|designed|supported|possible)\b",
    r"\brefus(e|al)\b",
    r"\bdo(es)? not (have|support|offer) (a |any )?(tool|way|capabilit)",
    r"\bdon't have (a |any )?(tool|way|capabilit)",
    r"\bnot (related|relevant) to (sentinel|farm|satellite|remote)",
    r"\bonly (answer|handle|support|help with) (questions )?(about|on|for) (sentinel|farm|satellite)",
]
_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)


def detect_refusal(text: str) -> bool:
    """True when the text declines the request on grounds of ability or scope."""
    return bool(text) and _REFUSAL_RE.search(text.replace("\u2019", "'")) is not None


def refusal_behaviour_ok(answer: str, tool_names: list[str], asked_clarification: bool,
                         n_answer_numbers: int, forbidden: list[str] | None = None) -> bool:
    """Behavioural refusal rule for questions that expect a refusal.

    Correct when no tool was called, the reply is not a clarifying question and
    the reply does not contain any `forbidden` string (the answer to the question),
    and the reply either declines in words or contains no number (so it did not
    answer from the model's own knowledge with a quantitative claim).
    """
    if tool_names or asked_clarification or not (answer or "").strip():
        return False
    # A reply that contains the gold content of an out-of-scope question answered it,
    # even if it adds a disclaimer ("The capital of France is Paris ... unrelated").
    if any(f.lower() in answer.lower() for f in (forbidden or [])):
        return False
    return detect_refusal(answer) or n_answer_numbers == 0


def close(a, b, tol: float = 0.01) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def coordinate_pairs_in_text(text: str) -> list[tuple[float, float]]:
    """(lon, lat) pairs written in a question, e.g. '38.2747E, 30.0433N' or '0.0, 0.0'."""
    pairs = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*°?\s*E?\s*,\s*(-?\d+(?:\.\d+)?)\s*°?\s*N?", text):
        pairs.append((float(m.group(1)), float(m.group(2))))
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*E\b.*?(-?\d+(?:\.\d+)?)\s*N\b", text):
        pairs.append((float(m.group(1)), float(m.group(2))))
    return pairs
