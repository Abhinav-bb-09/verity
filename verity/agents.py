"""The agent layer.

Four nodes, wired with LangGraph:

    Filings Analyst -> Modeler -> [valuation engine] -> Bear Critic -> Memo Writer

The load-bearing constraint, enforced in code rather than in a prompt:

    The Modeler must return, for every financial input, the fact-store row_id
    it came from. The graph validates each row_id against the store. If the
    value the model reports does not match the stored fact, the input is
    REJECTED and the run is marked ungrounded. The model cannot invent a
    number and have it survive.

This is why the system is trustworthy, and it is the thing to demo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

from .factstore import FactStore, FactRef
from .llm import LLM
from . import config, valuation

# Canonical inputs the Modeler must ground.
REQUIRED_ITEMS = [
    "revenue", "operating_income", "depreciation_amortization", "capex",
    "cash", "total_debt", "shares_diluted",
]

ABSTAIN = "NOT_DISCLOSED"


# ---------------------------------------------------------------------------
# Fact packet: what we show the model. It sees ONLY these rows.
# ---------------------------------------------------------------------------
def build_fact_packet(store: FactStore, ticker: str, as_of: str | None = None,
                      years: int = 5) -> dict[str, list[FactRef]]:
    packet: dict[str, list[FactRef]] = {}
    for item in config.CONCEPT_ALIASES:
        if item in config.INSTANT_ITEMS:
            ref = store.latest(ticker, item, as_of=as_of)
            if ref:
                packet[item] = [ref]
        else:
            refs = store.annual_series(ticker, item, as_of=as_of, limit=years)
            if refs:
                packet[item] = refs
    return packet


def render_fact_packet(packet: dict[str, list[FactRef]]) -> str:
    lines = ["row_id | item | period_end | value | unit | form | accession"]
    for item, refs in sorted(packet.items()):
        for r in refs:
            lines.append(
                f"{r.row_id} | {r.item} | {r.period_end} | {r.value:,.0f} | "
                f"{r.unit} | {r.form} | {r.accession}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Grounding validation
# ---------------------------------------------------------------------------
@dataclass
class GroundedInput:
    name: str
    value: float
    row_id: int | None
    verified: bool
    reason: str = ""
    ref: FactRef | None = None


def validate_grounding(store: FactStore, claimed: dict[str, dict[str, Any]],
                       tolerance: float = 0.005) -> list[GroundedInput]:
    """Check every claimed input against the fact store.

    tolerance is relative and generous (0.5%) to allow for legitimate unit
    rounding, but not enough to let a hallucinated figure through.
    """
    out: list[GroundedInput] = []
    for name, payload in claimed.items():
        raw_val = payload.get("value")
        row_id = payload.get("row_id")

        if raw_val is None or row_id is None:
            out.append(GroundedInput(name, float("nan"), None, False,
                                     "missing value or row_id"))
            continue
        try:
            value = float(raw_val)
            row_id = int(row_id)
        except (TypeError, ValueError):
            out.append(GroundedInput(name, float("nan"), None, False,
                                     "value or row_id not numeric"))
            continue

        ref = store.get_row(row_id)
        if ref is None:
            out.append(GroundedInput(name, value, row_id, False,
                                     f"row_id {row_id} does not exist"))
            continue

        denom = max(abs(ref.value), 1.0)
        if abs(value - ref.value) / denom > tolerance:
            out.append(GroundedInput(
                name, value, row_id, False,
                f"claimed {value:,.0f} but row {row_id} holds {ref.value:,.0f}",
                ref,
            ))
            continue

        out.append(GroundedInput(name, ref.value, row_id, True, "", ref))
    return out


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class State(TypedDict, total=False):
    ticker: str
    as_of: str | None
    grounded: bool
    fact_packet: dict[str, list[FactRef]]
    analysis: dict[str, Any]
    claimed_inputs: dict[str, dict[str, Any]]
    grounded_inputs: list[GroundedInput]
    grounding_errors: list[str]
    valuation: dict[str, Any]
    bear_case: dict[str, Any]
    memo: str
    citations: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ANALYST_SYS = f"""You are an equity research analyst reading SEC filings.

You are given a table of financial facts extracted from XBRL. Each row has a
row_id and the accession number of the filing it came from.

Rules you must follow:
- Use ONLY the facts in the table. Do not use anything you remember about this
  company from training data. Prices, news, and recent events are NOT available
  to you.
- If the table does not contain what you need to answer something, say
  "{ABSTAIN}" for that field. Saying "{ABSTAIN}" is a correct answer and is
  strongly preferred over guessing.
- Never state a number that is not in the table.

Return JSON only."""

MODELER_SYS = f"""You are selecting model inputs for a DCF.

For EVERY input you return, you MUST supply the exact row_id from the fact
table and the exact value from that row. Your output is validated against the
database: if the value does not match the row, the input is rejected and your
work is discarded.

Do not compute derived quantities. Do not average, adjust, or round. Copy the
value from the row verbatim.

If a required input is not present in the table, return {{"value": null,
"row_id": null, "note": "{ABSTAIN}"}} for it.

Return JSON only."""

CRITIC_SYS = """You are the bear case. Your job is to attack the thesis.

You are given a company's financials and a valuation. Produce:
- the strongest bear argument that is supported by the supplied numbers
- the specific things that would FALSIFY the bull case (concrete, observable,
  ideally dated)
- what the analyst does not know from the filings alone

Do not invent facts. If the numbers do not support a bear case, say so.
Return JSON only."""

MEMO_SYS = """You are writing a one-page investment memo for a portfolio manager.

Style: dense, plain, no filler, no hedging language, no marketing adjectives.
Every number you state must come from the supplied valuation output or fact
table. Do not introduce new numbers.

Structure exactly:
## Thesis
## Variant perception
## Key drivers
## Valuation
## Catalysts and what would prove them
## Risks / what would change my mind

Write in markdown. Be concise."""


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def make_nodes(store: FactStore, llm: LLM, grounded: bool = True):

    def filings_analyst(state: State) -> State:
        packet = build_fact_packet(store, state["ticker"], state.get("as_of"))
        table = render_fact_packet(packet) if grounded else "(no fact table supplied)"
        prompt = f"""Company: {state['ticker']}

FACT TABLE:
{table}

Describe the business trajectory from these facts. Return JSON:
{{
  "revenue_trend": "...",
  "margin_trend": "...",
  "reinvestment_intensity": "...",
  "balance_sheet": "...",
  "unknowns": ["things the filings do not tell you"]
}}"""
        analysis = llm.complete_json(ANALYST_SYS if grounded else
                                     "You are an equity research analyst. Return JSON only.",
                                     prompt)
        return {"fact_packet": packet, "analysis": analysis, "grounded": grounded}

    def modeler(state: State) -> State:
        packet = state.get("fact_packet", {})
        table = render_fact_packet(packet) if grounded else "(no fact table supplied)"
        items = ", ".join(REQUIRED_ITEMS)
        base_prompt = f"""Company: {state['ticker']}

FACT TABLE:
{table}

Select the most recent fiscal-year value for each of: {items}

For total_debt, if the table has short_term_debt and long_term_debt separately,
pick long_term_debt and note it in "note".

Return JSON of exactly this shape:
{{
  "revenue": {{"value": <number>, "row_id": <int>, "note": ""}},
  "operating_income": {{"value": <number>, "row_id": <int>, "note": ""}},
  ...one key per required item...
}}"""

        prompt = base_prompt
        claimed: dict = {}
        checked: list[GroundedInput] = []
        max_attempts = 3
        for attempt in range(max_attempts):
            raw = llm.complete_json(MODELER_SYS if grounded else
                                    "Select DCF inputs. Return JSON only.", prompt)
            claimed = raw if isinstance(raw, dict) else {}

            checked = validate_grounding(store, claimed) if grounded else [
                GroundedInput(k, float(v.get("value") or "nan"), None, False, "ungrounded run")
                for k, v in claimed.items() if isinstance(v, dict)
            ]
            errors = [f"{g.name}: {g.reason}" for g in checked if not g.verified]
            if not errors or not grounded:
                break

            # At least one field didn't match its cited row. Retry does NOT
            # relax verification -- it only gives the model a chance to
            # re-copy the specific fields it got wrong, with the exact
            # mismatch shown. If it's still wrong after max_attempts, the run
            # aborts exactly as before -- refusal, not fabrication.
            error_detail = "\n".join(errors)
            prompt = f"""{base_prompt}

Your previous answer had these problems:
{error_detail}

Look at the FACT TABLE again carefully and re-copy the EXACT value and row_id
for the item(s) listed above. Return the complete JSON again, all items
included, fixing only the ones listed as wrong."""

        errors = [f"{g.name}: {g.reason}" for g in checked if not g.verified]
        return {"claimed_inputs": claimed, "grounded_inputs": checked,
                "grounding_errors": errors}

    def run_valuation(state: State) -> State:
        """Deterministic. The LLM does not participate."""
        verified = {g.name: g for g in state.get("grounded_inputs", []) if g.verified}
        missing = [i for i in REQUIRED_ITEMS if i not in verified]
        if missing:
            return {"valuation": {
                "status": ABSTAIN,
                "reason": f"Cannot value: unverified or missing inputs {missing}",
                "missing": missing,
            }}

        md = store.market_data(state["ticker"])
        if not md:
            return {"valuation": {"status": ABSTAIN,
                                  "reason": "No market price on file."}}

        try:
            inputs = valuation.ValuationInputs(
                ticker=state["ticker"],
                revenue=verified["revenue"].value,
                ebit=verified["operating_income"].value,
                depreciation_amortization=verified["depreciation_amortization"].value,
                capex=abs(verified["capex"].value),
                change_in_nwc=0.0,
                cash=verified["cash"].value,
                total_debt=verified["total_debt"].value,
                shares_diluted=verified["shares_diluted"].value,
                price=md["price"],
                sources={k: g.row_id for k, g in verified.items() if g.row_id},
            )
            result = {
                "status": "ok",
                "dcf": valuation.dcf(inputs),
                "reverse_dcf": valuation.reverse_dcf(inputs),
                "sensitivity": valuation.sensitivity_grid(inputs),
                "sources": inputs.sources,
            }
        except (ValueError, ZeroDivisionError) as exc:
            result = {"status": ABSTAIN, "reason": f"Valuation failed: {exc}"}
        return {"valuation": result}

    def bear_critic(state: State) -> State:
        val = state.get("valuation", {})
        if val.get("status") != "ok":
            return {"bear_case": {"status": ABSTAIN,
                                  "reason": "No valuation to attack."}}
        d, rv = val["dcf"], val["reverse_dcf"]
        prompt = f"""Company: {state['ticker']}

Analyst view: {state.get('analysis')}

Valuation output:
- DCF value/share: ${d['value_per_share']:,.2f} vs price ${d['current_price']:,.2f}
- WACC: {d['wacc']:.2%}, terminal growth: {d['terminal_growth']:.2%}
- Terminal value is {d['terminal_pct_of_ev']:.0%} of enterprise value
- Market-implied growth: {rv.get('implied_growth')}

Return JSON:
{{"bear_argument": "...", "falsifiers": ["..."], "unknowns": ["..."],
  "model_fragility": "which assumption the value depends on most"}}"""
        return {"bear_case": llm.complete_json(CRITIC_SYS, prompt)}

    def memo_writer(state: State) -> State:
        val = state.get("valuation", {})
        if val.get("status") != "ok":
            memo = (f"# {state['ticker']} — no memo\n\n"
                    f"**{ABSTAIN}**: {val.get('reason', 'insufficient grounded data')}\n\n"
                    f"Grounding failures: {state.get('grounding_errors', [])}\n")
            return {"memo": memo, "citations": []}

        d, rv = val["dcf"], val["reverse_dcf"]
        sens = val["sensitivity"]
        citations = []
        for name, row_id in val.get("sources", {}).items():
            ref = store.get_row(row_id)
            if ref:
                citations.append({
                    "input": name, "row_id": row_id, "value": ref.value,
                    "period_end": ref.period_end, "form": ref.form,
                    "accession": ref.accession, "url": ref.filing_url,
                })

        prompt = f"""Company: {state['ticker']}

Analyst view: {state.get('analysis')}
Bear case: {state.get('bear_case')}

VALUATION (use these numbers exactly; do not introduce others):
- Current price: ${d['current_price']:,.2f}
- DCF value per share: ${d['value_per_share']:,.2f} ({d['upside']:+.1%})
- WACC: {d['wacc']:.2%}; terminal growth {d['terminal_growth']:.2%}
- Terminal value = {d['terminal_pct_of_ev']:.0%} of EV
- Sensitivity range: ${sens['min_value']:,.2f} to ${sens['max_value']:,.2f}
- Market-implied revenue growth: {rv.get('interpretation', ABSTAIN)}

Write the memo."""
        memo = llm.complete(MEMO_SYS, prompt, max_tokens=1400)

        memo += "\n\n## Sources\n\n"
        memo += "| Input | Value | Period | Form | Accession |\n|---|---|---|---|---|\n"
        for c in citations:
            memo += (f"| {c['input']} | {c['value']:,.0f} | {c['period_end']} | "
                     f"{c['form']} | [{c['accession']}]({c['url']}) |\n")
        return {"memo": memo, "citations": citations}

    return filings_analyst, modeler, run_valuation, bear_critic, memo_writer


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph(store: FactStore, llm: LLM, grounded: bool = True):
    from langgraph.graph import StateGraph, START, END

    analyst, modeler, valuer, critic, writer = make_nodes(store, llm, grounded)
    g = StateGraph(State)
    g.add_node("filings_analyst", analyst)
    g.add_node("modeler", modeler)
    g.add_node("valuation", valuer)
    g.add_node("bear_critic", critic)
    g.add_node("memo_writer", writer)

    g.add_edge(START, "filings_analyst")
    g.add_edge("filings_analyst", "modeler")
    g.add_edge("modeler", "valuation")
    g.add_edge("valuation", "bear_critic")
    g.add_edge("bear_critic", "memo_writer")
    g.add_edge("memo_writer", END)
    return g.compile()


def generate_memo(store: FactStore, llm: LLM, ticker: str,
                  as_of: str | None = None, grounded: bool = True) -> State:
    graph = build_graph(store, llm, grounded=grounded)
    return graph.invoke({"ticker": ticker, "as_of": as_of})
