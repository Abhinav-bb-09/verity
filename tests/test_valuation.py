"""Tests for the deterministic valuation engine.

These matter for two reasons:
  1. If the arithmetic is wrong, every memo is wrong.
  2. In an interview, "I wrote a pytest suite that checks the DCF against a
     hand-computed perpetuity" is a concrete answer to "how do you know it works".
"""
from __future__ import annotations

import math
import pytest

from verity import config
from verity.valuation import (
    ValuationInputs, cost_of_equity, wacc, project_fcff, dcf,
    reverse_dcf, sensitivity_grid, multiples, comps_valuation, _median,
)


def make_inputs(**overrides) -> ValuationInputs:
    base = dict(
        ticker="TEST",
        revenue=1_000.0,
        ebit=200.0,
        depreciation_amortization=100.0,
        capex=120.0,
        change_in_nwc=10.0,
        cash=200.0,
        total_debt=500.0,
        shares_diluted=100.0,
        price=25.0,
    )
    base.update(overrides)
    return ValuationInputs(**base)


# -- cost of capital --------------------------------------------------------
def test_capm_is_linear_in_beta():
    assert cost_of_equity(0.04, 1.0, 0.05) == pytest.approx(0.09)
    assert cost_of_equity(0.04, 2.0, 0.05) == pytest.approx(0.14)


def test_wacc_weights_sum_to_one():
    cc = wacc(make_inputs())
    assert cc["equity_weight"] + cc["debt_weight"] == pytest.approx(1.0)


def test_wacc_between_debt_and_equity_cost():
    cc = wacc(make_inputs())
    assert cc["after_tax_cost_of_debt"] < cc["wacc"] < cc["cost_of_equity"]


def test_all_equity_firm_wacc_equals_cost_of_equity():
    cc = wacc(make_inputs(total_debt=0.0))
    assert cc["wacc"] == pytest.approx(cc["cost_of_equity"])


def test_wacc_raises_on_zero_capital():
    with pytest.raises(ValueError):
        wacc(make_inputs(price=0.0, total_debt=0.0))


# -- projection -------------------------------------------------------------
def test_projection_length_matches_forecast_horizon():
    assert len(project_fcff(make_inputs())) == config.FORECAST_YEARS


def test_revenue_compounds_at_specified_growth():
    inp = make_inputs(revenue_growth=[0.10] * config.FORECAST_YEARS)
    proj = project_fcff(inp)
    assert proj[0]["revenue"] == pytest.approx(1_100.0)
    assert proj[-1]["revenue"] == pytest.approx(1_000.0 * 1.10 ** config.FORECAST_YEARS)


def test_fcff_identity_holds_each_year():
    """FCFF must equal NOPAT + D&A - CapEx - dNWC, by construction."""
    for row in project_fcff(make_inputs()):
        expected = row["nopat"] + row["da"] - row["capex"] - row["change_nwc"]
        assert row["fcff"] == pytest.approx(expected)


def test_zero_growth_means_no_working_capital_investment():
    inp = make_inputs(revenue_growth=[0.0] * config.FORECAST_YEARS)
    for row in project_fcff(inp):
        assert row["change_nwc"] == pytest.approx(0.0)


# -- DCF --------------------------------------------------------------------
def test_dcf_matches_hand_computed_perpetuity():
    """Zero growth, no reinvestment drag: value should equal a flat perpetuity.

    Constructed so FCFF is identical every year, then checked against the
    closed-form growing perpetuity discounted from t=0.
    """
    inp = make_inputs(
        revenue_growth=[0.0] * config.FORECAST_YEARS,
        ebit_margin=[0.20] * config.FORECAST_YEARS,
        da_pct_revenue=0.10,
        capex_pct_revenue=0.10,   # D&A == CapEx, so they cancel
        terminal_growth=0.0,
    )
    result = dcf(inp)
    r = result["wacc"]
    fcff = 1_000.0 * 0.20 * (1 - inp.tax_rate)   # NOPAT only; D&A and CapEx cancel

    # Every projected FCFF should equal that constant.
    for row in result["projection"]:
        assert row["fcff"] == pytest.approx(fcff)

    # Flat perpetuity from t=1 discounted at r is simply FCFF / r.
    assert result["enterprise_value"] == pytest.approx(fcff / r, rel=1e-9)


def test_equity_value_is_ev_less_net_debt():
    result = dcf(make_inputs())
    assert result["equity_value"] == pytest.approx(
        result["enterprise_value"] - (500.0 - 200.0)
    )


def test_higher_wacc_lowers_value():
    inp = make_inputs()
    base = dcf(inp)["value_per_share"]
    higher = dcf(inp, wacc_override=wacc(inp)["wacc"] + 0.02)["value_per_share"]
    assert higher < base


def test_higher_terminal_growth_raises_value():
    inp = make_inputs()
    base = dcf(inp)["value_per_share"]
    higher = dcf(inp, terminal_growth_override=inp.terminal_growth + 0.005)["value_per_share"]
    assert higher > base


def test_dcf_rejects_terminal_growth_above_wacc():
    """The classic modelling error. It must fail loudly, not silently."""
    with pytest.raises(ValueError, match="must exceed terminal growth"):
        dcf(make_inputs(), terminal_growth_override=0.50)


def test_terminal_value_share_is_reported_and_sane():
    result = dcf(make_inputs())
    assert 0.0 < result["terminal_pct_of_ev"] < 1.0


def test_value_is_monotonically_increasing_in_growth():
    inp = make_inputs()
    values = [
        dcf(inp, growth_override=[g] * config.FORECAST_YEARS)["value_per_share"]
        for g in (0.00, 0.05, 0.10, 0.15)
    ]
    assert values == sorted(values)


# -- reverse DCF ------------------------------------------------------------
def test_reverse_dcf_recovers_a_known_growth_rate():
    """Round trip: price the stock off a known growth rate, then solve for it."""
    inp = make_inputs()
    known_g = 0.08
    pinned = wacc(inp)["wacc"]
    implied_price = dcf(inp, growth_override=[known_g] * config.FORECAST_YEARS,
                        wacc_override=pinned)["value_per_share"]

    inp2 = make_inputs(price=implied_price)
    result = reverse_dcf(inp2, fixed_wacc=pinned)

    assert result["converged"] is True
    assert result["implied_growth"] == pytest.approx(known_g, abs=1e-4)


def test_reverse_dcf_wacc_circularity_is_documented_and_pinned():
    """Without pinning, the solved growth shifts because changing the price
    changes the equity weight in WACC. The engine must expose that, not hide it."""
    inp = make_inputs()
    free = reverse_dcf(inp)
    pinned = reverse_dcf(inp, fixed_wacc=0.12)
    assert free["wacc_used"] != pinned["wacc_used"]
    assert free["implied_growth"] != pinned["implied_growth"]


def test_reverse_dcf_reports_failure_rather_than_guessing():
    """An absurd price must return converged=False, never a fabricated number.

    This is the abstention principle applied to arithmetic: the engine says
    'I cannot explain this' instead of returning a plausible-looking value.
    """
    result = reverse_dcf(make_inputs(price=1_000_000.0))
    assert result["converged"] is False
    assert result["implied_growth"] is None
    assert "outside the achievable value range" in result["reason"]


# -- sensitivity ------------------------------------------------------------
def test_sensitivity_grid_shape_and_ordering():
    grid = sensitivity_grid(make_inputs())
    assert len(grid["grid"]) == len(grid["wacc_range"])
    assert all(len(row) == len(grid["growth_range"]) for row in grid["grid"])
    # Within a row (fixed WACC), value rises with terminal growth.
    for row in grid["grid"]:
        vals = [v for v in row if v is not None]
        assert vals == sorted(vals)


def test_sensitivity_handles_undefined_cells():
    """Cells where terminal growth >= WACC are undefined and must be None."""
    grid = sensitivity_grid(make_inputs(), wacc_range=[0.05], growth_range=[0.01, 0.09])
    assert grid["grid"][0][1] is None


# -- comps ------------------------------------------------------------------
def test_median_handles_even_and_odd_and_nan():
    assert _median([1, 2, 3]) == 2
    assert _median([1, 2, 3, 4]) == 2.5
    assert _median([1.0, float("nan"), 3.0]) == 2.0
    assert _median([]) is None


def test_multiples_return_none_on_nonpositive_denominator():
    m = multiples(ev=1000, market_cap=800, revenue=0, ebitda=-50, ebit=100, net_income=0)
    assert m["ev_sales"] is None      # zero revenue
    assert m["ev_ebitda"] is None     # negative EBITDA
    assert m["pe"] is None            # zero earnings
    assert m["ev_ebit"] == pytest.approx(10.0)


def test_comps_valuation_against_identical_peers():
    """If peers are identical to the target, implied value must equal the
    target's own price. This is the sanity check that the EV bridge is right."""
    def firm(ticker, price):
        shares, net_debt = 100.0, 300.0
        mcap = price * shares
        return dict(ticker=ticker, price=price, shares_diluted=shares,
                    net_debt=net_debt, market_cap=mcap, ev=mcap + net_debt,
                    revenue=1000.0, ebitda=300.0, ebit=200.0, net_income=120.0)

    target = firm("TGT", 25.0)
    peers = [firm("P1", 25.0), firm("P2", 25.0), firm("P3", 25.0)]
    result = comps_valuation(target, peers)

    for key, val in result["implied_price_per_share"].items():
        assert val == pytest.approx(25.0), f"{key} implied {val}, expected 25.0"
    assert result["implied_median"] == pytest.approx(25.0)
    assert result["n_peers"] == 3


def test_comps_skips_multiples_with_negative_fundamentals():
    def firm(ticker, ebitda, net_income):
        shares, net_debt, price = 100.0, 300.0, 25.0
        mcap = price * shares
        return dict(ticker=ticker, price=price, shares_diluted=shares,
                    net_debt=net_debt, market_cap=mcap, ev=mcap + net_debt,
                    revenue=1000.0, ebitda=ebitda, ebit=200.0, net_income=net_income)

    target = firm("TGT", -50.0, -10.0)   # loss-making target
    peers = [firm("P1", 300.0, 120.0), firm("P2", 320.0, 130.0)]
    result = comps_valuation(target, peers)

    assert "ev_ebitda" not in result["implied_price_per_share"]
    assert "pe" not in result["implied_price_per_share"]
    assert "ev_sales" in result["implied_price_per_share"]


def test_inputs_reject_mismatched_assumption_vectors():
    with pytest.raises(ValueError, match="length"):
        make_inputs(revenue_growth=[0.05, 0.05])   # too short
