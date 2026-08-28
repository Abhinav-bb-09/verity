"""Verity — Streamlit front end.

Kept deliberately plain. The demo is the grounding behaviour, not the chrome:
show the fact table, show the memo, then show the audit panel proving every
number traces to a filing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from verity import config
from verity.factstore import FactStore
from verity.agents import build_fact_packet, generate_memo
from verity.evaluate import score_numeric_faithfulness, score_citation_coverage

st.set_page_config(page_title="Verity — Grounded Equity Research", layout="wide")

st.title("Verity")
st.caption(
    "Agentic equity research over SEC filings. Every number in every memo "
    "resolves to a specific XBRL fact in a specific filing — or the system "
    "refuses to produce the memo."
)


@st.cache_resource
def get_store() -> FactStore | None:
    if not Path(config.DB_PATH).exists():
        return None
    return FactStore()


store = get_store()
if store is None:
    st.error(
        f"No fact store at `{config.DB_PATH}`. Run ingestion first:\n\n"
        "```\nexport SEC_USER_AGENT='Your Name your@email.com'\n"
        "python -m verity.ingest --all\n```"
    )
    st.stop()

stats = store.stats()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Companies", stats["companies"])
c2.metric("XBRL facts", f"{stats['total_facts']:,}")
c3.metric("Filings", f"{stats['filings_indexed']:,}")
c4.metric("Accessions", f"{stats['distinct_accessions']:,}")

tickers = sorted({r[0] for r in store.coverage_by_ticker()})
tab_facts, tab_memo, tab_metrics = st.tabs(
    ["Fact store", "Generate memo", "Evaluation"]
)

# ---------------------------------------------------------------------------
with tab_facts:
    st.subheader("Point-in-time fact store")
    left, right = st.columns([1, 3])
    with left:
        ticker = st.selectbox("Company", tickers, key="facts_ticker")
        as_of = st.date_input("As of (hides later filings)", value=None,
                              key="facts_asof")
    packet = build_fact_packet(store, ticker,
                               as_of=as_of.isoformat() if as_of else None)
    rows = [{
        "row_id": r.row_id, "item": r.item, "period_end": r.period_end,
        "value": r.value, "unit": r.unit, "form": r.form,
        "filed": r.filed_date, "accession": r.accession,
    } for refs in packet.values() for r in refs]
    with right:
        if rows:
            st.dataframe(pd.DataFrame(rows).sort_values(["item", "period_end"],
                                                        ascending=[True, False]),
                         use_container_width=True, height=460)
            st.caption(
                "Setting an as-of date drops facts filed after it. This is what "
                "keeps any historical analysis free of look-ahead bias."
            )
        else:
            st.info("No facts visible at that date.")

# ---------------------------------------------------------------------------
with tab_memo:
    st.subheader("Generate a research memo")
    col1, col2 = st.columns([1, 1])
    memo_ticker = col1.selectbox("Company", tickers, key="memo_ticker")
    grounded = col2.toggle("Fact store grounding", value=True,
                           help="Turn off to see what the same model does "
                                "without access to the filings.")

    if not os.getenv("GROQ_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        st.warning("Set GROQ_API_KEY (or OPENAI_API_KEY) to generate memos.")

    if st.button("Run pipeline", type="primary"):
        from verity.llm import LLM
        with st.spinner("Filings analyst → modeler → valuation → bear critic → memo"):
            try:
                llm = LLM()
                state = generate_memo(store, llm, memo_ticker, grounded=grounded)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Pipeline failed: {exc}")
                st.stop()

        val = state.get("valuation", {})
        if val.get("status") != "ok":
            st.error(f"**Refused to produce a memo.** {val.get('reason', '')}")
            if state.get("grounding_errors"):
                st.write("Grounding failures:")
                for e in state["grounding_errors"]:
                    st.code(e)
            st.info(
                "This is the intended behaviour. Unverified inputs mean no "
                "valuation, and no valuation means no memo."
            )
        else:
            d = val["dcf"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Price", f"${d['current_price']:,.2f}")
            m2.metric("DCF value/share", f"${d['value_per_share']:,.2f}",
                      f"{d['upside']:+.1%}")
            m3.metric("WACC", f"{d['wacc']:.2%}")
            m4.metric("Terminal % of EV", f"{d['terminal_pct_of_ev']:.0%}")

            rv = val["reverse_dcf"]
            if rv.get("converged"):
                st.info(f"**Reverse DCF** — {rv['interpretation']}")
            else:
                st.warning(f"**Reverse DCF did not converge** — {rv['reason']}")

            st.markdown(state["memo"])

            with st.expander("Audit: numeric faithfulness"):
                f = score_numeric_faithfulness(store, memo_ticker, state["memo"], val)
                c = score_citation_coverage(store, state["memo"], state["citations"])
                a1, a2, a3 = st.columns(3)
                a1.metric("Numeric faithfulness",
                          f"{f['faithfulness_pct']}%" if f["faithfulness_pct"] is not None else "n/a")
                a2.metric("Claims checked", f["total_numeric_claims"])
                a3.metric("Citations resolvable",
                          f"{c['resolvable_pct']}%" if c["resolvable_pct"] is not None else "n/a")
                if f["unverified_examples"]:
                    st.write("Unverified claims:")
                    st.dataframe(pd.DataFrame(f["unverified_examples"]),
                                 use_container_width=True)

            with st.expander("Sensitivity: WACC × terminal growth"):
                s = val["sensitivity"]
                grid = pd.DataFrame(
                    s["grid"],
                    index=[f"WACC {r:.2%}" for r in s["wacc_range"]],
                    columns=[f"g {g:.2%}" for g in s["growth_range"]],
                )
                st.dataframe(grid.style.format("{:,.2f}", na_rep="—"),
                             use_container_width=True)

# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("Evaluation report")
    report_path = Path("eval_output/evaluation_report.json")
    if not report_path.exists():
        st.info("Run `python -m verity.evaluate --tickers ...` to produce a report.")
    else:
        report = json.loads(report_path.read_text())
        ab = report.get("ab_test", {})
        ga = report.get("abstention_grounded", {})
        agg = report.get("aggregate_faithfulness", {})

        st.markdown("**Grounded vs ungrounded**")
        b1, b2, b3 = st.columns(3)
        b1.metric("Hallucination, ungrounded",
                  f"{ab.get('hallucination_rate_ungrounded_pct')}%")
        b2.metric("Hallucination, grounded",
                  f"{ab.get('hallucination_rate_grounded_pct')}%",
                  f"-{ab.get('absolute_reduction_pp')} pp")
        b3.metric("Correct abstention", f"{ga.get('abstention_rate_pct')}%")

        st.markdown("**Memo faithfulness**")
        d1, d2 = st.columns(2)
        d1.metric("Numeric faithfulness", f"{agg.get('faithfulness_pct')}%")
        d2.metric("Claims checked", f"{agg.get('total_numeric_claims')}")

        with st.expander("Per-question detail"):
            st.dataframe(pd.DataFrame(ga.get("detail", [])),
                         use_container_width=True)
