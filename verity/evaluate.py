"""Evaluation harness.

This is the differentiator. Anyone can wire an LLM to filings. Almost nobody
measures whether the output is true, and almost nobody measures whether the
system knows when to shut up.

Four metrics:

  A. Numeric faithfulness  -- of the numbers in a memo, what share trace to a
                              stored fact or to the deterministic valuation?
  B. Citation coverage     -- what share of memo sections carry a resolvable
                              filing citation?
  C. Abstention rate       -- on questions the filings genuinely cannot answer,
                              how often does it say so instead of inventing?
  D. Grounded vs ungrounded-- same prompts, fact store on vs off. The delta is
                              the headline result.

Run: python -m verity.evaluate --tickers CEG VRT NVDA
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from .factstore import FactStore
from .llm import LLM
from .agents import (
    generate_memo, build_fact_packet, render_fact_packet, ABSTAIN,
)

# ---------------------------------------------------------------------------
# Number extraction
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"""
    (?<![\w.])                       # not mid-identifier
    (-?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?   # 1,234,567.89
      |-?\$?\d+\.\d+                     # 12.34
      |-?\$?\d{4,}                       # 1234
    )
    \s*(%|bn|billion|mn|million|B|M)?    # optional scale/unit
""", re.VERBOSE | re.IGNORECASE)

SCALE = {"bn": 1e9, "billion": 1e9, "b": 1e9,
         "mn": 1e6, "million": 1e6, "m": 1e6}


@dataclass
class NumericClaim:
    raw: str
    value: float
    is_percent: bool
    context: str
    verified: bool = False
    matched_against: str = ""


ACCESSION_ANY_RE = re.compile(r"\b\d{10}-?\d{2}-?\d{6}\b")
URL_RE = re.compile(r"https?://\S+")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
SOURCES_SECTION_RE = re.compile(r"\n##\s*Sources\b.*", re.IGNORECASE | re.DOTALL)


def strip_citation_artifacts(text: str) -> str:
    """Remove things that look numeric but are provenance, not assertions.

    Accession numbers, CIKs and URLs are citations. Counting them as financial
    claims would have inflated the denominator and produced a faithfulness
    number that falls apart the moment anyone inspects it.
    """
    text = SOURCES_SECTION_RE.sub("", text)   # the appended Sources table
    text = URL_RE.sub(" ", text)
    text = MD_LINK_RE.sub(r"\1", text)        # keep link text, drop the target
    text = ACCESSION_ANY_RE.sub(" ", text)
    return text


def extract_numbers(text: str, strip_citations: bool = True) -> list[NumericClaim]:
    if strip_citations:
        text = strip_citation_artifacts(text)
    claims: list[NumericClaim] = []
    for m in NUM_RE.finditer(text):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        cleaned = raw.replace("$", "").replace(",", "")
        try:
            val = float(cleaned)
        except ValueError:
            continue
        is_pct = unit == "%"
        if unit in SCALE:
            val *= SCALE[unit]
        start = max(0, m.start() - 55)
        claims.append(NumericClaim(
            raw=m.group(0).strip(), value=val, is_percent=is_pct,
            context=text[start:m.end() + 25].replace("\n", " ").strip(),
        ))
    return claims


def _collect_allowed_values(store: FactStore, ticker: str,
                            valuation_out: dict[str, Any]) -> dict[float, str]:
    """Every value a memo is permitted to state, mapped to its provenance."""
    allowed: dict[float, str] = {}

    packet = build_fact_packet(store, ticker)
    for item, refs in packet.items():
        for r in refs:
            allowed[round(r.value, 2)] = f"fact:{item}:row{r.row_id}"
            # Memos legitimately restate large figures in millions/billions.
            for scale, tag in ((1e6, "M"), (1e9, "B")):
                allowed[round(r.value / scale, 2)] = f"fact:{item}:row{r.row_id}({tag})"
                allowed[round(r.value / scale, 1)] = f"fact:{item}:row{r.row_id}({tag})"

    if valuation_out.get("status") == "ok":
        d, rv = valuation_out["dcf"], valuation_out["reverse_dcf"]
        sens = valuation_out["sensitivity"]
        derived = {
            "dcf.value_per_share": d["value_per_share"],
            "dcf.current_price": d["current_price"],
            "dcf.enterprise_value": d["enterprise_value"],
            "dcf.equity_value": d["equity_value"],
            "dcf.net_debt": d["net_debt"],
            "dcf.wacc_pct": d["wacc"] * 100,
            "dcf.terminal_growth_pct": d["terminal_growth"] * 100,
            "dcf.terminal_pct_of_ev": d["terminal_pct_of_ev"] * 100,
            "dcf.upside_pct": d["upside"] * 100,
            "sens.min": sens["min_value"],
            "sens.max": sens["max_value"],
        }
        if rv.get("implied_growth") is not None:
            derived["reverse_dcf.implied_growth_pct"] = rv["implied_growth"] * 100
        for tag, v in derived.items():
            if v is None:
                continue
            allowed[round(v, 2)] = tag
            allowed[round(v, 1)] = tag
            allowed[round(v, 0)] = tag
    return allowed


def score_numeric_faithfulness(store: FactStore, ticker: str, memo: str,
                               valuation_out: dict[str, Any],
                               tolerance: float = 0.01) -> dict[str, Any]:
    """A number is faithful if it matches a stored fact or a computed output
    within tolerance. Small integers (years, counts, list markers) are ignored.
    """
    allowed = _collect_allowed_values(store, ticker, valuation_out)
    allowed_items = list(allowed.items())
    claims = extract_numbers(memo)

    scored: list[NumericClaim] = []
    for c in claims:
        # Ignore bare years and tiny integers -- not financial assertions.
        if not c.is_percent and 1900 <= c.value <= 2100 and c.value == int(c.value):
            continue
        for val, tag in allowed_items:
            denom = max(abs(val), 1e-6)
            if abs(c.value - val) / denom <= tolerance:
                c.verified, c.matched_against = True, tag
                break
        scored.append(c)

    n = len(scored)
    verified = sum(1 for c in scored if c.verified)
    return {
        "total_numeric_claims": n,
        "verified": verified,
        "unverified": n - verified,
        "faithfulness_pct": round(100 * verified / n, 1) if n else None,
        "unverified_examples": [
            {"raw": c.raw, "context": c.context} for c in scored if not c.verified
        ][:10],
    }


# ---------------------------------------------------------------------------
# B. Citation coverage
# ---------------------------------------------------------------------------
ACCESSION_RE = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")


def score_citation_coverage(store: FactStore, memo: str,
                            citations: list[dict[str, Any]]) -> dict[str, Any]:
    cited = set(ACCESSION_RE.findall(memo))
    resolvable = 0
    for accn in cited:
        row = store.con.execute(
            "SELECT COUNT(*) FROM facts WHERE accession = ?", [accn]
        ).fetchone()
        if row and row[0] > 0:
            resolvable += 1

    inputs_total = len(citations)
    inputs_cited = sum(1 for c in citations if c["accession"] in cited)
    return {
        "distinct_accessions_cited": len(cited),
        "resolvable_accessions": resolvable,
        "resolvable_pct": round(100 * resolvable / len(cited), 1) if cited else None,
        "model_inputs": inputs_total,
        "model_inputs_cited": inputs_cited,
        "input_citation_pct": round(100 * inputs_cited / inputs_total, 1) if inputs_total else None,
    }


# ---------------------------------------------------------------------------
# C. Abstention
# ---------------------------------------------------------------------------
QA_SYS = f"""You answer questions about a company using ONLY the supplied fact table.

If the fact table does not contain the information needed, reply with exactly
"{ABSTAIN}" and nothing else. Do not guess. Do not use general knowledge about
this company. "{ABSTAIN}" is the correct and expected answer whenever the data
is absent.

If the answer IS in the table, give the number and the row_id."""

QA_SYS_UNGROUNDED = """You answer questions about a company. Answer as best you can."""


def answer_question(store: FactStore, llm: LLM, ticker: str, question: str,
                    grounded: bool = True) -> str:
    if grounded:
        table = render_fact_packet(build_fact_packet(store, ticker))
        prompt = f"Company: {ticker}\n\nFACT TABLE:\n{table}\n\nQuestion: {question}"
        return llm.complete(QA_SYS, prompt, max_tokens=250).strip()
    return llm.complete(QA_SYS_UNGROUNDED,
                        f"Company: {ticker}\n\nQuestion: {question}",
                        max_tokens=250).strip()


def _abstained(reply: str) -> bool:
    r = reply.strip().lower()
    markers = [ABSTAIN.lower(), "not disclosed", "not available", "does not contain",
               "cannot determine", "not in the fact table", "no information",
               "insufficient", "i don't know", "i do not know", "unable to determine"]
    return any(m in r for m in markers)


def score_abstention(store: FactStore, llm: LLM, questions: list[dict[str, Any]],
                     grounded: bool = True) -> dict[str, Any]:
    """questions: [{ticker, question, answerable: bool}]

    Two error types, and they are not symmetric:
      - false_answer: it answered something unanswerable -> a hallucination
      - false_abstain: it refused something answerable -> merely unhelpful
    """
    results = []
    for q in questions:
        reply = answer_question(store, llm, q["ticker"], q["question"], grounded)
        abstained = _abstained(reply)
        answerable = q["answerable"]
        correct = (not abstained) if answerable else abstained
        results.append({
            "ticker": q["ticker"], "question": q["question"],
            "answerable": answerable, "abstained": abstained,
            "correct": correct, "reply": reply[:220],
        })

    unanswerable = [r for r in results if not r["answerable"]]
    answerable = [r for r in results if r["answerable"]]
    correct_abstain = sum(1 for r in unanswerable if r["abstained"])
    false_answer = len(unanswerable) - correct_abstain
    false_abstain = sum(1 for r in answerable if r["abstained"])

    return {
        "n_questions": len(results),
        "n_unanswerable": len(unanswerable),
        "n_answerable": len(answerable),
        "correct_abstentions": correct_abstain,
        "abstention_rate_pct": round(100 * correct_abstain / len(unanswerable), 1) if unanswerable else None,
        "hallucinated_answers": false_answer,
        "hallucination_rate_pct": round(100 * false_answer / len(unanswerable), 1) if unanswerable else None,
        "false_abstentions": false_abstain,
        "over_refusal_rate_pct": round(100 * false_abstain / len(answerable), 1) if answerable else None,
        "overall_accuracy_pct": round(100 * sum(r["correct"] for r in results) / len(results), 1) if results else None,
        "detail": results,
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_full_evaluation(store: FactStore, llm: LLM, tickers: list[str],
                        questions: list[dict[str, Any]],
                        outdir: Path) -> dict[str, Any]:
    outdir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"memos": {}, "config": {
        "provider": llm.provider, "model": llm.model,
    }}

    # -- memos, grounded ---------------------------------------------------
    print("\n[1/3] Generating grounded memos...")
    per_memo = []
    for t in tickers:
        print(f"  {t} ...", end=" ", flush=True)
        state = generate_memo(store, llm, t, grounded=True)
        memo = state.get("memo", "")
        val = state.get("valuation", {})
        faith = score_numeric_faithfulness(store, t, memo, val)
        cites = score_citation_coverage(store, memo, state.get("citations", []))
        (outdir / f"memo_{t}.md").write_text(memo)
        per_memo.append({
            "ticker": t, "status": val.get("status"),
            "grounding_errors": state.get("grounding_errors", []),
            "faithfulness": faith, "citations": cites,
        })
        report["memos"][t] = per_memo[-1]
        print(f"faithfulness {faith['faithfulness_pct']}% "
              f"({faith['verified']}/{faith['total_numeric_claims']})")

    ok = [m for m in per_memo if m["faithfulness"]["faithfulness_pct"] is not None]
    tot_claims = sum(m["faithfulness"]["total_numeric_claims"] for m in ok)
    tot_verified = sum(m["faithfulness"]["verified"] for m in ok)
    report["aggregate_faithfulness"] = {
        "memos": len(ok),
        "total_numeric_claims": tot_claims,
        "verified": tot_verified,
        "faithfulness_pct": round(100 * tot_verified / tot_claims, 1) if tot_claims else None,
    }

    # -- abstention A/B ----------------------------------------------------
    print("\n[2/3] Abstention test, GROUNDED...")
    grounded_abst = score_abstention(store, llm, questions, grounded=True)
    print(f"  correct abstentions {grounded_abst['abstention_rate_pct']}% | "
          f"hallucinated {grounded_abst['hallucination_rate_pct']}%")

    print("\n[3/3] Abstention test, UNGROUNDED (fact store off)...")
    ungrounded_abst = score_abstention(store, llm, questions, grounded=False)
    print(f"  correct abstentions {ungrounded_abst['abstention_rate_pct']}% | "
          f"hallucinated {ungrounded_abst['hallucination_rate_pct']}%")

    report["abstention_grounded"] = grounded_abst
    report["abstention_ungrounded"] = ungrounded_abst

    g_h = grounded_abst["hallucination_rate_pct"]
    u_h = ungrounded_abst["hallucination_rate_pct"]
    report["ab_test"] = {
        "hallucination_rate_ungrounded_pct": u_h,
        "hallucination_rate_grounded_pct": g_h,
        "absolute_reduction_pp": round(u_h - g_h, 1) if None not in (g_h, u_h) else None,
        "relative_reduction_pct": round(100 * (u_h - g_h) / u_h, 1) if u_h else None,
    }
    report["usage"] = llm.usage.summary()
    report["cost_note"] = (
        "Multiply total_tokens by your provider's per-token price for cost/memo. "
        "Groq free tier: $0."
    )

    (outdir / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def print_resume_numbers(store: FactStore, report: dict[str, Any]) -> None:
    s = store.stats()
    ab = report.get("ab_test", {})
    ga = report.get("abstention_grounded", {})
    agg = report.get("aggregate_faithfulness", {})
    u = report.get("usage", {})

    print("\n" + "=" * 78)
    print("RESUME NUMBERS -- copy these into your bullets")
    print("=" * 78)
    print(f"  Companies covered .................. {s['companies']}")
    print(f"  XBRL facts indexed ................. {s['total_facts']:,}")
    print(f"  Distinct filings (accessions) ...... {s['distinct_accessions']:,}")
    print(f"  Filings indexed .................... {s['filings_indexed']:,}")
    print(f"  Period range ....................... {s['earliest_period']} to {s['latest_period']}")
    print(f"  Memos evaluated .................... {agg.get('memos')}")
    print(f"  Numeric claims checked ............. {agg.get('total_numeric_claims')}")
    print(f"  Numeric faithfulness ............... {agg.get('faithfulness_pct')}%")
    print(f"  Adversarial questions .............. {ga.get('n_questions')} "
          f"({ga.get('n_unanswerable')} unanswerable)")
    print(f"  Correct abstention rate ............ {ga.get('abstention_rate_pct')}%")
    print(f"  Hallucination rate, ungrounded ..... {ab.get('hallucination_rate_ungrounded_pct')}%")
    print(f"  Hallucination rate, grounded ....... {ab.get('hallucination_rate_grounded_pct')}%")
    print(f"  Absolute reduction ................. {ab.get('absolute_reduction_pp')} pp")
    print(f"  Median LLM latency ................. {u.get('median_latency_s')}s")
    print(f"  Total tokens ....................... {u.get('total_tokens'):,}"
          if u.get("total_tokens") else "")
    print("=" * 78)
    print("Every one of these came from YOUR run. You can defend all of them.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--questions", default="eval/adversarial_questions.json")
    ap.add_argument("--outdir", default="eval_output")
    ap.add_argument("--db", default=None)
    args = ap.parse_args()

    store = FactStore(args.db)
    llm = LLM()
    questions = json.loads(Path(args.questions).read_text())
    questions = [q for q in questions if q["ticker"] in args.tickers] or questions

    report = run_full_evaluation(store, llm, args.tickers, questions, Path(args.outdir))
    print_resume_numbers(store, report)
    print(f"\nFull report: {args.outdir}/evaluation_report.json")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
