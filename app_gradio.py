"""Verity — Gradio front end for Hugging Face Spaces.

Same underlying logic as the Streamlit version (verity.factstore,
verity.agents, verity.evaluate are untouched) -- only the UI layer differs,
because HF Spaces' Gradio SDK cannot run a Streamlit script directly.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from verity import config
from verity.factstore import FactStore
from verity.agents import build_fact_packet, generate_memo
from verity.evaluate import score_numeric_faithfulness, score_citation_coverage


def get_store() -> FactStore | None:
    if not Path(config.DB_PATH).exists():
        return None
    return FactStore()


STORE = get_store()
TICKERS = sorted({r[0] for r in STORE.coverage_by_ticker()}) if STORE else []


def coverage_markdown() -> str:
    if STORE is None:
        return (
            f"**No fact store found at `{config.DB_PATH}`.** "
            "Make sure `verity.duckdb` was uploaded alongside the code."
        )
    s = STORE.stats()
    return (
        f"**Companies:** {s['companies']} &nbsp;|&nbsp; "
        f"**XBRL facts:** {s['total_facts']:,} &nbsp;|&nbsp; "
        f"**Filings:** {s['filings_indexed']:,} &nbsp;|&nbsp; "
        f"**Accessions:** {s['distinct_accessions']:,}"
    )


def load_facts(ticker: str, as_of: str) -> pd.DataFrame:
    if STORE is None or not ticker:
        return pd.DataFrame()
    packet = build_fact_packet(STORE, ticker, as_of=as_of or None)
    rows = [{
        "row_id": r.row_id, "item": r.item, "period_end": r.period_end,
        "value": r.value, "unit": r.unit, "form": r.form,
        "filed": r.filed_date, "accession": r.accession,
    } for refs in packet.values() for r in refs]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["item", "period_end"], ascending=[True, False])


def run_pipeline(ticker: str, grounded: bool):
    """Returns (metrics_md, memo_md, audit_md, sensitivity_df)."""
    if STORE is None:
        return "No fact store loaded.", "", "", pd.DataFrame()
    if not ticker:
        return "Pick a company first.", "", "", pd.DataFrame()
    if not os.getenv("GROQ_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        return "GROQ_API_KEY is not set in this Space's secrets.", "", "", pd.DataFrame()

    from verity.llm import LLM
    try:
        llm = LLM()
        state = generate_memo(STORE, llm, ticker, grounded=grounded)
    except Exception as exc:  # noqa: BLE001
        return f"Pipeline failed: {exc}", "", "", pd.DataFrame()

    val = state.get("valuation", {})
    if val.get("status") != "ok":
        reason = val.get("reason", "insufficient grounded data")
        errors = state.get("grounding_errors", [])
        metrics_md = (
            f"### Refused to produce a memo\n\n**{reason}**\n\n"
            + (f"Grounding failures:\n" + "\n".join(f"- {e}" for e in errors) if errors else "")
            + "\n\nThis is the intended behaviour: unverified inputs mean no valuation, "
              "and no valuation means no memo."
        )
        return metrics_md, "", "", pd.DataFrame()

    d, rv = val["dcf"], val["reverse_dcf"]
    metrics_md = (
        f"### Valuation\n\n"
        f"| Price | DCF value/share | WACC | Terminal % of EV |\n"
        f"|---|---|---|---|\n"
        f"| ${d['current_price']:,.2f} | ${d['value_per_share']:,.2f} ({d['upside']:+.1%}) "
        f"| {d['wacc']:.2%} | {d['terminal_pct_of_ev']:.0%} |\n\n"
    )
    if rv.get("converged"):
        metrics_md += f"**Reverse DCF:** {rv['interpretation']}\n"
    else:
        metrics_md += f"**Reverse DCF did not converge:** {rv['reason']}\n"

    memo_md = state["memo"]

    f = score_numeric_faithfulness(STORE, ticker, memo_md, val)
    c = score_citation_coverage(STORE, memo_md, state["citations"])
    audit_md = (
        f"### Audit\n\n"
        f"**Numeric faithfulness:** {f['faithfulness_pct']}% "
        f"({f['verified']}/{f['total_numeric_claims']} claims verified)\n\n"
        f"**Citations resolvable:** {c['resolvable_pct']}%\n"
    )
    if f["unverified_examples"]:
        audit_md += "\n**Unverified claims:**\n" + "\n".join(
            f"- {e['raw']}" for e in f["unverified_examples"]
        )

    sens = val["sensitivity"]
    sens_df = pd.DataFrame(
        sens["grid"],
        index=[f"WACC {r:.2%}" for r in sens["wacc_range"]],
        columns=[f"g {g:.2%}" for g in sens["growth_range"]],
    ).round(2)

    return metrics_md, memo_md, audit_md, sens_df


def load_eval_report() -> str:
    report_path = Path("eval_output/evaluation_report.json")
    if not report_path.exists():
        return "Run `python -m verity.evaluate` locally and upload `eval_output/` to see this."
    report = json.loads(report_path.read_text())
    ab = report.get("ab_test", {})
    ga = report.get("abstention_grounded", {})
    agg = report.get("aggregate_faithfulness", {})
    return (
        f"### Grounded vs ungrounded\n\n"
        f"| Hallucination (ungrounded) | Hallucination (grounded) | Correct abstention |\n"
        f"|---|---|---|\n"
        f"| {ab.get('hallucination_rate_ungrounded_pct')}% "
        f"| {ab.get('hallucination_rate_grounded_pct')}% "
        f"| {ga.get('abstention_rate_pct')}% |\n\n"
        f"### Memo faithfulness\n\n"
        f"Numeric faithfulness: **{agg.get('faithfulness_pct')}%** "
        f"across {agg.get('total_numeric_claims')} claims checked in "
        f"{agg.get('memos')} memos.\n"
    )


with gr.Blocks(title="Verity") as demo:
    gr.Markdown("# Verity")
    gr.Markdown(
        "Agentic equity research over SEC filings. Every number in every memo "
        "resolves to a specific XBRL fact in a specific filing, or the system "
        "refuses to produce the memo."
    )
    gr.Markdown(coverage_markdown())

    with gr.Tab("Fact store"):
        with gr.Row():
            ticker_dd1 = gr.Dropdown(TICKERS, label="Company", value=TICKERS[0] if TICKERS else None)
            as_of_tb = gr.Textbox(label="As of (YYYY-MM-DD, optional)", placeholder="leave blank for latest")
        facts_out = gr.Dataframe(label="Point-in-time fact store")
        ticker_dd1.change(load_facts, [ticker_dd1, as_of_tb], facts_out)
        as_of_tb.submit(load_facts, [ticker_dd1, as_of_tb], facts_out)
        demo.load(load_facts, [ticker_dd1, as_of_tb], facts_out)

    with gr.Tab("Generate memo"):
        with gr.Row():
            ticker_dd2 = gr.Dropdown(TICKERS, label="Company", value=TICKERS[0] if TICKERS else None)
            grounded_cb = gr.Checkbox(label="Fact store grounding", value=True)
        run_btn = gr.Button("Run pipeline", variant="primary")
        metrics_md = gr.Markdown()
        memo_md = gr.Markdown()
        audit_md = gr.Markdown()
        sens_df = gr.Dataframe(label="Sensitivity: WACC x terminal growth")
        run_btn.click(run_pipeline, [ticker_dd2, grounded_cb],
                      [metrics_md, memo_md, audit_md, sens_df])

    with gr.Tab("Evaluation"):
        gr.Markdown(load_eval_report())

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
