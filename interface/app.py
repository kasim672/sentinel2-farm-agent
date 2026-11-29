"""Gradio interface for the Sentinel-2 farm QA agent.

Shows the question box, farm/date selectors, status, a concise tool-execution
summary (no hidden chain-of-thought), numbers with provenance, and a
downloadable JSON of the full structured result.

If no LLM backend is reachable it falls back to a direct deterministic
tool call so the UI is still demonstrable, and labels it clearly as
"direct tool call (no LLM)".
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE = ROOT / "configs" / "farm_catalogue.geojson"
LLM_CFG = ROOT / "configs" / "llm.yaml"


def _farm_ids():
    gj = json.loads(CATALOGUE.read_text())
    return [f["properties"]["farm_id"] for f in gj["features"]]


def _run(question, farm_id, date):
    import sys
    sys.path.insert(0, str(ROOT))
    from agent import loop
    from agent.llm import build_backend
    from tools import tools as T

    # Try the configured LLM; on any failure fall back to a direct tool call.
    try:
        cfg = yaml.safe_load(LLM_CFG.read_text())
        backend = build_backend(cfg)
        res = loop.run_agent(backend, question)
        if res.llm_error:
            raise RuntimeError(res.llm_error)
        summary = "\n".join(
            f"- {r.name}({r.arguments}) -> {'ok' if r.ok else r.error_code}"
            for r in res.tool_calls
        )
        status = f"LLM backend: {res.backend}"
        payload = {
            "answer": res.answer,
            "tool_calls": [r.__dict__ for r in res.tool_calls],
            "provenance": res.provenance,
            "backend": res.backend,
        }
    except Exception as exc:  # noqa: BLE001
        farm = T.identify_farm(farm_id=farm_id)
        stats = T.calculate_ndvi_statistics(farm.lon, farm.lat, date)
        status = f"direct tool call (no LLM): {exc}"
        if hasattr(stats, "model_dump"):
            payload = {"ndvi_statistics": stats.model_dump()}
            summary = f"- calculate_ndvi_statistics({farm_id}, {date}) -> ok"
        else:
            payload = {"error": stats.model_dump()}
            summary = f"- calculate_ndvi_statistics -> {stats.code}"

    out = ROOT / "interface" / "last_result.json"
    out.write_text(json.dumps(payload, indent=2, default=str))
    return status, summary, json.dumps(payload, indent=2, default=str), str(out)


def build_ui():
    import gradio as gr

    with gr.Blocks(title="Sentinel-2 Farm QA Agent") as demo:
        gr.Markdown("# Sentinel-2 Farm QA Agent\nAsk quantitative, temporal "
                    "questions about Sentinel-2 imagery of demo farms.")
        with gr.Row():
            q = gr.Textbox(label="Question",
                           value="What was the mean NDVI of this farm on this date?")
            farm = gr.Dropdown(_farm_ids(), label="Farm", value=_farm_ids()[0])
            date = gr.Textbox(label="Date (YYYY-MM-DD)", value="2023-05-15")
        btn = gr.Button("Ask")
        status = gr.Textbox(label="Status")
        summary = gr.Textbox(label="Tool execution (no hidden reasoning)", lines=5)
        js = gr.Code(label="Structured result (numbers + provenance)", language="json")
        dl = gr.File(label="Download JSON")
        btn.click(_run, [q, farm, date], [status, summary, js, dl])
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=7860, share=False)
