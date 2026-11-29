"""Numeric grounding verifier.

Extracts every number in an LLM answer and checks it against numbers found in
that conversation's tool outputs. Allowed: rounding to the displayed precision,
ha <-> m2 <-> km2, and percent <-> fraction. Dates, STAC ids and years are
ignored because they are identifiers, not computed values.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

NUM = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[\d:.+Z-]*)?\b")
ITEM = re.compile(r"\bS2[AB]_\w+\b")
YEAR = re.compile(r"^(19|20)\d{2}$")
FACTORS = (1.0, 1e-4, 1e4, 1e-6, 1e6, 100.0, 0.01)  # ha<->m2<->km2, % <-> fraction


def collect_numbers(obj: Any) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out += collect_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += collect_numbers(v)
    elif isinstance(obj, str):
        s = ITEM.sub(" ", DATE.sub(" ", obj))
        out += [float(m.replace(",", "")) for m in NUM.findall(s)]
    return out


def extract_answer_numbers(text: str) -> list[tuple[str, float]]:
    s = ITEM.sub(" ", DATE.sub(" ", text))
    res = []
    for m in NUM.findall(s):
        v = float(m.replace(",", ""))
        if YEAR.match(m.strip()):
            continue
        res.append((m, v))
    return res


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def _supported(tok: str, v: float, pool: Iterable[float]) -> bool:
    tol = 0.5 * 10 ** (-_decimals(tok)) + 1e-9
    for p in pool:
        for f in FACTORS:
            q = p * f
            if abs(q - v) <= tol * max(1.0, 1.0) or abs(abs(q) - abs(v)) <= tol:
                return True
            if q != 0 and abs(q - v) / abs(q) <= 0.005 and tol >= 0.5 * 10 ** (-_decimals(tok)):
                return True
    return False


def verify_numbers(answer: str, tool_outputs: list[Any], allowed_extra: Iterable[float] = ()) -> dict:
    """Return {'unsupported': [...], 'n_numbers': int, 'ok': bool}."""
    pool = []
    for t in tool_outputs:
        pool += collect_numbers(t)
    pool += list(allowed_extra)
    nums = extract_answer_numbers(answer)
    bad = [tok for tok, v in nums if not _supported(tok, v, pool)]
    return {"n_numbers": len(nums), "unsupported": bad, "ok": not bad}
