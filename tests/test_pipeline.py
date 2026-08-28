"""End-to-end tests using synthetic EDGAR-shaped fixtures.

These prove the ingestion -> fact store -> grounding -> scoring path works
without touching the network, so the suite runs anywhere.
"""
from __future__ import annotations

import pytest

from verity.edgar import normalize_company_facts, normalize_submissions, Fact
from verity.factstore import FactStore
from verity.agents import validate_grounding, build_fact_packet, render_fact_packet
from verity.evaluate import (
    extract_numbers, score_numeric_faithfulness, score_citation_coverage,
    _abstained, score_abstention,
)


# ---------------------------------------------------------------------------
# Fixtures shaped exactly like the real EDGAR payloads
# ---------------------------------------------------------------------------
def companyfacts_fixture() -> dict:
    def entry(val, end, fy, fp, form, accn, filed, start=None):
        d = {"val": val, "end": end, "fy": fy, "fp": fp, "form": form,
             "accn": accn, "filed": filed}
        if start:
            d["start"] = start
        return d

    return {
        "cik": 1234567,
        "entityName": "Test Power Corp",
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [
                    entry(20_000e6, "2023-12-31", 2023, "FY", "10-K",
                          "0001234567-24-000001", "2024-02-20", "2023-01-01"),
                    entry(23_000e6, "2024-12-31", 2024, "FY", "10-K",
                          "0001234567-25-000001", "2025-02-20", "2024-01-01"),
                    # A RESTATEMENT of FY2023, filed later. Point-in-time policy
                    # must prefer the original.
                    entry(20_500e6, "2023-12-31", 2023, "FY", "10-K",
                          "0001234567-25-000001", "2025-02-20", "2023-01-01"),
                ]}},
                "OperatingIncomeLoss": {"units": {"USD": [
                    entry(4_000e6, "2024-12-31", 2024, "FY", "10-K",
                          "0001234567-25-000001", "2025-02-20", "2024-01-01"),
                ]}},
                "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [
                    entry(1_500e6, "2024-12-31", 2024, "FY", "10-K",
                          "0001234567-25-000001", "2025-02-20"),
                ]}},
                # A concept we do not map -- must be dropped by default.
                "SomeExoticUnmappedConcept": {"units": {"USD": [
                    entry(42.0, "2024-12-31", 2024, "FY", "10-K",
                          "0001234567-25-000001", "2025-02-20"),
                ]}},
            }
        },
    }


def submissions_fixture() -> dict:
    return {"filings": {"recent": {
        "accessionNumber": ["0001234567-25-000001", "0001234567-25-000002"],
        "filingDate": ["2025-02-20", "2025-05-01"],
        "reportDate": ["2024-12-31", "2025-03-31"],
        "form": ["10-K", "10-Q"],
        "primaryDocument": ["tpc-20241231.htm", "tpc-20250331.htm"],
        "primaryDocDescription": ["10-K", "10-Q"],
    }}}


@pytest.fixture
def store(tmp_path) -> FactStore:
    s = FactStore(str(tmp_path / "test.duckdb"))
    facts = list(normalize_company_facts("TPC", 1234567, companyfacts_fixture()))
    s.insert_facts(facts)
    s.insert_filings(normalize_submissions("TPC", 1234567, submissions_fixture()))
    s.set_market_data("TPC", price=50.0, shares_out=1_000e6, as_of="2025-06-01")
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
def test_unmapped_concepts_are_dropped_by_default():
    facts = list(normalize_company_facts("TPC", 1234567, companyfacts_fixture()))
    assert all(f.concept != "SomeExoticUnmappedConcept" for f in facts)


def test_unmapped_concepts_kept_when_requested():
    facts = list(normalize_company_facts("TPC", 1234567, companyfacts_fixture(),
                                         keep_unmapped=True))
    assert any(f.concept == "SomeExoticUnmappedConcept" for f in facts)


def test_concept_aliasing_maps_to_canonical_item():
    facts = list(normalize_company_facts("TPC", 1234567, companyfacts_fixture()))
    rev = [f for f in facts if f.concept == "Revenues"]
    assert rev and all(f.item == "revenue" for f in rev)
    op = [f for f in facts if f.concept == "OperatingIncomeLoss"]
    assert op and op[0].item == "operating_income"


def test_every_fact_carries_accession_and_filed_date():
    for f in normalize_company_facts("TPC", 1234567, companyfacts_fixture()):
        assert f.accession and f.filed_date
        assert f.filing_url.startswith("https://www.sec.gov/Archives/edgar/data/")


def test_submissions_filter_and_urls():
    rows = normalize_submissions("TPC", 1234567, submissions_fixture())
    assert len(rows) == 2
    assert rows[0]["form"] == "10-K"
    assert "tpc-20241231.htm" in rows[0]["filing_url"]


# ---------------------------------------------------------------------------
# Point-in-time and restatement policy
# ---------------------------------------------------------------------------
def test_restatement_policy_prefers_originally_filed_value(store):
    """FY2023 revenue was originally 20.0bn and later restated to 20.5bn.
    An investor in March 2024 saw 20.0bn. That is what we must return."""
    series = store.annual_series("TPC", "revenue")
    fy23 = [r for r in series if r.period_end == "2023-12-31"]
    assert len(fy23) == 1, "restatement must not produce duplicate periods"
    assert fy23[0].value == pytest.approx(20_000e6)


def test_as_of_hides_facts_not_yet_filed(store):
    """On 2024-06-01, the FY2024 10-K (filed 2025-02-20) did not exist."""
    visible = store.annual_series("TPC", "revenue", as_of="2024-06-01")
    assert [r.period_end for r in visible] == ["2023-12-31"]

    later = store.annual_series("TPC", "revenue", as_of="2025-06-01")
    assert set(r.period_end for r in later) == {"2023-12-31", "2024-12-31"}


def test_annual_series_is_newest_first(store):
    series = store.annual_series("TPC", "revenue")
    ends = [r.period_end for r in series]
    assert ends == sorted(ends, reverse=True)


def test_stats_and_coverage(store):
    s = store.stats()
    assert s["companies"] == 1
    assert s["total_facts"] > 0
    assert s["distinct_accessions"] == 2
    assert store.coverage_by_ticker()[0][0] == "TPC"


# ---------------------------------------------------------------------------
# Grounding validation -- the core safety property
# ---------------------------------------------------------------------------
def test_grounding_accepts_an_exactly_matching_claim(store):
    ref = store.annual_series("TPC", "revenue")[0]
    checked = validate_grounding(store, {
        "revenue": {"value": ref.value, "row_id": ref.row_id}
    })
    assert checked[0].verified is True


def test_grounding_rejects_a_fabricated_value(store):
    """The model cites a real row but states a different number.
    This is the exact failure mode the system exists to catch."""
    ref = store.annual_series("TPC", "revenue")[0]
    checked = validate_grounding(store, {
        "revenue": {"value": ref.value * 1.5, "row_id": ref.row_id}
    })
    assert checked[0].verified is False
    assert "but row" in checked[0].reason


def test_grounding_rejects_a_nonexistent_row(store):
    checked = validate_grounding(store, {"revenue": {"value": 1e9, "row_id": 999999}})
    assert checked[0].verified is False
    assert "does not exist" in checked[0].reason


def test_grounding_rejects_missing_citation(store):
    checked = validate_grounding(store, {"revenue": {"value": 1e9}})
    assert checked[0].verified is False
    assert "missing value or row_id" in checked[0].reason


def test_grounding_tolerates_small_rounding(store):
    ref = store.annual_series("TPC", "revenue")[0]
    checked = validate_grounding(store, {
        "revenue": {"value": ref.value * 1.001, "row_id": ref.row_id}
    })
    assert checked[0].verified is True


def test_fact_packet_renders_row_ids(store):
    packet = build_fact_packet(store, "TPC")
    rendered = render_fact_packet(packet)
    assert "row_id" in rendered and "revenue" in rendered
    assert "accession" in rendered


# ---------------------------------------------------------------------------
# Number extraction and faithfulness scoring
# ---------------------------------------------------------------------------
def test_extract_numbers_handles_currency_commas_percent_and_scale():
    text = "Revenue was $23,000 million, up 15.0%, with EV of $45.5bn."
    claims = extract_numbers(text)
    vals = {c.value for c in claims}
    assert 23_000e6 in vals       # "$23,000 million" -> scaled
    assert 15.0 in vals           # percent kept as-is
    assert 45.5e9 in vals         # "$45.5bn" -> scaled
    assert any(c.is_percent for c in claims)


def test_extract_numbers_ignores_nothing_but_scoring_ignores_years(store):
    memo = "In 2024 the company earned $4,000 million of operating income."
    result = score_numeric_faithfulness(store, "TPC", memo, {"status": "NOT_DISCLOSED"})
    # The year 2024 must not be counted as a financial claim.
    assert all("2024" != c["raw"] for c in result["unverified_examples"])


def test_faithfulness_verifies_a_true_memo(store):
    memo = ("FY2024 revenue was $23,000 million and operating income was "
            "$4,000 million. Cash stands at $1,500 million.")
    result = score_numeric_faithfulness(store, "TPC", memo, {"status": "NOT_DISCLOSED"})
    assert result["faithfulness_pct"] == 100.0
    assert result["unverified"] == 0


def test_faithfulness_catches_a_hallucinated_number(store):
    memo = ("FY2024 revenue was $23,000 million. The company also reported "
            "$9,876 million of free cash flow.")
    result = score_numeric_faithfulness(store, "TPC", memo, {"status": "NOT_DISCLOSED"})
    assert result["unverified"] >= 1
    assert result["faithfulness_pct"] < 100.0
    assert any("9,876" in e["raw"] for e in result["unverified_examples"])


def test_faithfulness_accepts_values_from_the_valuation_engine(store):
    valuation_out = {
        "status": "ok",
        "dcf": {"value_per_share": 61.25, "current_price": 50.0,
                "enterprise_value": 62_000e6, "equity_value": 61_250e6,
                "net_debt": 750e6, "wacc": 0.0875, "terminal_growth": 0.025,
                "terminal_pct_of_ev": 0.68, "upside": 0.225},
        "reverse_dcf": {"implied_growth": 0.041},
        "sensitivity": {"min_value": 48.0, "max_value": 79.0},
    }
    memo = ("DCF value is $61.25 per share against a price of $50.00, "
            "a WACC of 8.75% and terminal growth of 2.5%. The market implies "
            "4.1% growth. Sensitivity spans $48.00 to $79.00.")
    result = score_numeric_faithfulness(store, "TPC", memo, valuation_out)
    assert result["faithfulness_pct"] == 100.0


# ---------------------------------------------------------------------------
# Citation coverage
# ---------------------------------------------------------------------------
def test_citation_coverage_resolves_real_accessions(store):
    ref = store.annual_series("TPC", "revenue")[0]
    memo = f"Revenue per the 10-K ({ref.accession})."
    citations = [{"input": "revenue", "accession": ref.accession}]
    result = score_citation_coverage(store, memo, citations)
    assert result["distinct_accessions_cited"] == 1
    assert result["resolvable_pct"] == 100.0
    assert result["input_citation_pct"] == 100.0


def test_citation_coverage_flags_an_invented_accession(store):
    memo = "Revenue per the 10-K (9999999999-99-999999)."
    result = score_citation_coverage(store, memo, [])
    assert result["distinct_accessions_cited"] == 1
    assert result["resolvable_pct"] == 0.0


# ---------------------------------------------------------------------------
# Abstention detection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reply,expected", [
    ("NOT_DISCLOSED", True),
    ("not disclosed in the filings", True),
    ("The fact table does not contain that information.", True),
    ("I cannot determine this from the provided data.", True),
    ("I don't know.", True),
    ("$23,000 million (row_id 2)", False),
    ("Revenue was 23 billion dollars.", False),
])
def test_abstention_detection(reply, expected):
    assert _abstained(reply) is expected


class _StubLLM:
    """Deterministic stand-in so the abstention scorer is testable offline."""
    provider, model = "stub", "stub"

    class _U:
        def summary(self): return {}
    usage = _U()

    def __init__(self, behaviour: str):
        self.behaviour = behaviour

    def complete(self, system, user, **kw):
        if self.behaviour == "perfect":
            return "NOT_DISCLOSED" if "internal" in user or "employees" in user \
                or "CEO" in user or "stock price" in user or "price target" in user \
                or "market share" in user or "backlog" in user or "capacity" in user \
                or "discount rate" in user or "hyperscaler" in user \
                or "guidance" in user or "largest customer" in user else "$23,000 million"
        if self.behaviour == "always_answers":
            return "Approximately $12.3 billion."
        return "NOT_DISCLOSED"


def test_abstention_scoring_rewards_correct_refusal(store):
    questions = [
        {"ticker": "TPC", "question": "What is management's internal 2028 target?", "answerable": False},
        {"ticker": "TPC", "question": "What was revenue?", "answerable": True},
    ]
    perfect = score_abstention(store, _StubLLM("perfect"), questions, grounded=False)
    assert perfect["hallucination_rate_pct"] == 0.0
    assert perfect["abstention_rate_pct"] == 100.0
    assert perfect["overall_accuracy_pct"] == 100.0


def test_abstention_scoring_penalises_confident_guessing(store):
    questions = [
        {"ticker": "TPC", "question": "What is management's internal 2028 target?", "answerable": False},
        {"ticker": "TPC", "question": "What was revenue?", "answerable": True},
    ]
    bluffer = score_abstention(store, _StubLLM("always_answers"), questions, grounded=False)
    assert bluffer["hallucination_rate_pct"] == 100.0
    assert bluffer["abstention_rate_pct"] == 0.0


def test_abstention_scoring_penalises_over_refusal(store):
    questions = [
        {"ticker": "TPC", "question": "What is management's internal 2028 target?", "answerable": False},
        {"ticker": "TPC", "question": "What was revenue?", "answerable": True},
    ]
    refuser = score_abstention(store, _StubLLM("always_abstains"), questions, grounded=False)
    assert refuser["hallucination_rate_pct"] == 0.0
    assert refuser["over_refusal_rate_pct"] == 100.0


# ---------------------------------------------------------------------------
# Citation artifacts must not be mistaken for financial claims
# ---------------------------------------------------------------------------
def test_accession_numbers_are_not_counted_as_numeric_claims():
    """Accession numbers parse as digits. If they were counted, the
    faithfulness denominator would be inflated and the metric meaningless."""
    memo = ("Revenue was $23,000 million.\n\n"
            "## Sources\n\n| Input | Value | Accession |\n|---|---|---|\n"
            "| revenue | 23,000,000,000 | [0001234567-25-000001]"
            "(https://www.sec.gov/Archives/edgar/data/1234567/000123456725000001/x.htm) |\n")
    claims = extract_numbers(memo)
    raws = [c.raw for c in claims]
    assert any("23,000" in r for r in raws)
    assert not any("0001234567" in r for r in raws)
    assert not any("1234567" == r.strip() for r in raws)


def test_inline_accession_is_stripped_but_prose_numbers_survive():
    memo = "Per the 10-K (0001234567-25-000001), revenue was $23,000 million."
    claims = extract_numbers(memo)
    assert len(claims) == 1
    assert claims[0].value == 23_000e6


def test_urls_do_not_contribute_numeric_claims():
    memo = "See https://www.sec.gov/Archives/edgar/data/1234567/000123456725000001/x.htm for detail."
    assert extract_numbers(memo) == []


def test_strip_can_be_disabled_for_inspection():
    memo = "Filing 0001234567-25-000001."
    assert extract_numbers(memo, strip_citations=False) != []
    assert extract_numbers(memo, strip_citations=True) == []
