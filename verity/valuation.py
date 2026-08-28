"""Deterministic valuation engine.

No LLM touches this file. Every number a memo reports comes from here, and
every input carries the fact-store row_id it was drawn from.

Three lenses, deliberately:
  1. DCF            -- what is it worth on my assumptions?
  2. Comps          -- what does the market pay for similar businesses?
  3. Reverse DCF    -- what does today's price require me to believe?

(3) is the one that matters most in an interview. It reframes valuation from
"what is my target price" to "is the market's implied expectation achievable",
which is how expectations-based investors actually think.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import config


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
@dataclass
class ValuationInputs:
    ticker: str
    # Base-year financials (USD, absolute)
    revenue: float
    ebit: float
    depreciation_amortization: float
    capex: float
    change_in_nwc: float
    # Balance sheet
    cash: float
    total_debt: float
    shares_diluted: float
    # Market
    price: float
    # Assumptions
    revenue_growth: list[float] = field(default_factory=list)   # per forecast year
    ebit_margin: list[float] = field(default_factory=list)      # per forecast year
    tax_rate: float = config.DEFAULT_TAX_RATE
    beta: float = config.DEFAULT_BETA
    risk_free_rate: float = config.RISK_FREE_RATE
    equity_risk_premium: float = config.EQUITY_RISK_PREMIUM
    cost_of_debt: float = config.DEFAULT_COST_OF_DEBT
    terminal_growth: float = config.DEFAULT_TERMINAL_GROWTH
    # Ratios held flat across the forecast, expressed as % of revenue
    da_pct_revenue: float | None = None
    capex_pct_revenue: float | None = None
    nwc_pct_revenue_change: float = 0.02
    # Provenance: {input_name: fact_store_row_id}
    sources: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.da_pct_revenue is None:
            self.da_pct_revenue = self.depreciation_amortization / self.revenue if self.revenue else 0.0
        if self.capex_pct_revenue is None:
            self.capex_pct_revenue = self.capex / self.revenue if self.revenue else 0.0
        n = config.FORECAST_YEARS
        if not self.revenue_growth:
            self.revenue_growth = [0.05] * n
        if not self.ebit_margin:
            base = self.ebit / self.revenue if self.revenue else 0.10
            self.ebit_margin = [base] * n
        if len(self.revenue_growth) != n or len(self.ebit_margin) != n:
            raise ValueError(f"growth and margin vectors must both have length {n}")

    @property
    def net_debt(self) -> float:
        return self.total_debt - self.cash

    @property
    def market_cap(self) -> float:
        return self.price * self.shares_diluted

    @property
    def enterprise_value(self) -> float:
        return self.market_cap + self.net_debt


# ---------------------------------------------------------------------------
# Cost of capital
# ---------------------------------------------------------------------------
def cost_of_equity(risk_free_rate: float, beta: float, erp: float) -> float:
    """CAPM: Re = rf + beta * ERP"""
    return risk_free_rate + beta * erp


def wacc(inputs: ValuationInputs) -> dict[str, float]:
    """Weighted average cost of capital, market-value weighted.

    WACC = (E/V)*Re + (D/V)*Rd*(1 - t)

    Debt weight uses total debt (not net debt) because the tax shield attaches
    to gross interest expense, not to a net position.
    """
    e = inputs.market_cap
    d = max(inputs.total_debt, 0.0)
    v = e + d
    if v <= 0:
        raise ValueError("Total capital must be positive")
    re = cost_of_equity(inputs.risk_free_rate, inputs.beta, inputs.equity_risk_premium)
    rd_after_tax = inputs.cost_of_debt * (1 - inputs.tax_rate)
    w = (e / v) * re + (d / v) * rd_after_tax
    return {
        "wacc": w,
        "cost_of_equity": re,
        "after_tax_cost_of_debt": rd_after_tax,
        "equity_weight": e / v,
        "debt_weight": d / v,
    }


# ---------------------------------------------------------------------------
# Free cash flow projection
# ---------------------------------------------------------------------------
def project_fcff(inputs: ValuationInputs,
                 growth_override: list[float] | None = None) -> list[dict[str, float]]:
    """Unlevered free cash flow:

        FCFF = EBIT*(1-t) + D&A - CapEx - change in NWC

    D&A and CapEx are held at a constant share of revenue. Change in NWC is
    modelled as a fraction of incremental revenue, which is the standard
    working-capital-scales-with-sales assumption.
    """
    growth = growth_override if growth_override is not None else inputs.revenue_growth
    rows: list[dict[str, float]] = []
    revenue = inputs.revenue
    for year in range(config.FORECAST_YEARS):
        prev_revenue = revenue
        revenue = revenue * (1 + growth[year])
        ebit = revenue * inputs.ebit_margin[year]
        nopat = ebit * (1 - inputs.tax_rate)
        da = revenue * inputs.da_pct_revenue
        capex = revenue * inputs.capex_pct_revenue
        d_nwc = (revenue - prev_revenue) * inputs.nwc_pct_revenue_change
        fcff = nopat + da - capex - d_nwc
        rows.append({
            "year": year + 1, "revenue": revenue, "ebit": ebit, "nopat": nopat,
            "da": da, "capex": capex, "change_nwc": d_nwc, "fcff": fcff,
        })
    return rows


# ---------------------------------------------------------------------------
# DCF
# ---------------------------------------------------------------------------
def dcf(inputs: ValuationInputs,
        growth_override: list[float] | None = None,
        wacc_override: float | None = None,
        terminal_growth_override: float | None = None) -> dict[str, Any]:
    cc = wacc(inputs)
    r = wacc_override if wacc_override is not None else cc["wacc"]
    g = terminal_growth_override if terminal_growth_override is not None else inputs.terminal_growth

    if r <= g:
        raise ValueError(
            f"WACC ({r:.4f}) must exceed terminal growth ({g:.4f}); "
            "otherwise the terminal value is infinite or negative."
        )

    projection = project_fcff(inputs, growth_override)
    pv_explicit = 0.0
    for row in projection:
        discount = (1 + r) ** row["year"]
        row["discount_factor"] = 1 / discount
        row["pv_fcff"] = row["fcff"] / discount
        pv_explicit += row["pv_fcff"]

    terminal_fcff = projection[-1]["fcff"] * (1 + g)
    terminal_value = terminal_fcff / (r - g)
    pv_terminal = terminal_value / ((1 + r) ** config.FORECAST_YEARS)

    enterprise_value = pv_explicit + pv_terminal
    equity_value = enterprise_value - inputs.net_debt
    per_share = equity_value / inputs.shares_diluted if inputs.shares_diluted else float("nan")

    return {
        "wacc": r,
        "wacc_components": cc,
        "terminal_growth": g,
        "projection": projection,
        "pv_explicit": pv_explicit,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "terminal_pct_of_ev": pv_terminal / enterprise_value if enterprise_value else float("nan"),
        "enterprise_value": enterprise_value,
        "net_debt": inputs.net_debt,
        "equity_value": equity_value,
        "value_per_share": per_share,
        "current_price": inputs.price,
        "upside": (per_share / inputs.price - 1) if inputs.price else float("nan"),
    }


# ---------------------------------------------------------------------------
# Reverse DCF -- the interesting one
# ---------------------------------------------------------------------------
def reverse_dcf(inputs: ValuationInputs,
                lo: float = -0.50, hi: float = 1.00,
                tol: float = 1e-6, max_iter: int = 200,
                fixed_wacc: float | None = None) -> dict[str, Any]:
    """Solve for the constant annual revenue growth rate that makes the DCF
    value per share equal the current market price.

    Interpretation: "at $X, the market is asking you to believe this company
    compounds revenue at Y% for five years." You then argue whether Y is
    plausible against history, capacity, TAM, and base rates. That argument
    is the investment thesis.

    Solved by bisection because the value function is monotonically increasing
    in growth over any sane range, so bisection is robust and needs no
    derivative.

    A note on circularity, because an interviewer will ask:
    WACC is market-value weighted, so it depends on the equity value, which is
    what we are solving for. Practitioners resolve this either by iterating to
    convergence or by pinning weights to a target capital structure. We pin:
    WACC is computed once from the OBSERVED market price and held fixed
    through the solve. That is the honest choice here, because the whole point
    of a reverse DCF is to take the market price as given and ask what it
    implies. Pass fixed_wacc to override.
    """
    solve_wacc = fixed_wacc if fixed_wacc is not None else wacc(inputs)["wacc"]

    def value_at(g: float) -> float:
        return dcf(inputs,
                   growth_override=[g] * config.FORECAST_YEARS,
                   wacc_override=solve_wacc)["value_per_share"]

    v_lo, v_hi = value_at(lo), value_at(hi)
    target = inputs.price

    if not (v_lo <= target <= v_hi):
        return {
            "converged": False,
            "reason": (
                f"Market price {target:,.2f} lies outside the achievable value range "
                f"[{v_lo:,.2f}, {v_hi:,.2f}] for growth in [{lo:.0%}, {hi:.0%}]. "
                "No constant growth rate explains this price under the current "
                "margin and reinvestment assumptions."
            ),
            "implied_growth": None,
            "value_range": (v_lo, v_hi),
        }

    for _ in range(max_iter):
        mid = (lo + hi) / 2
        v_mid = value_at(mid)
        if abs(v_mid - target) < tol * max(1.0, abs(target)):
            break
        if v_mid < target:
            lo = mid
        else:
            hi = mid
    implied = (lo + hi) / 2

    return {
        "converged": True,
        "implied_growth": implied,
        "wacc_used": solve_wacc,
        "implied_value_check": value_at(implied),
        "current_price": target,
        "base_ebit_margin": inputs.ebit_margin[0],
        "interpretation": (
            f"At ${target:,.2f}, the market implies ~{implied:.1%} annual revenue growth "
            f"for {config.FORECAST_YEARS} years at a {inputs.ebit_margin[0]:.1%} EBIT margin."
        ),
    }


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------
def sensitivity_grid(inputs: ValuationInputs,
                     wacc_range: list[float] | None = None,
                     growth_range: list[float] | None = None) -> dict[str, Any]:
    """Value per share across WACC x terminal growth.

    Always show this. A single point estimate implies false precision, and any
    experienced investor will ask for the range immediately.
    """
    base_wacc = wacc(inputs)["wacc"]
    if wacc_range is None:
        wacc_range = [round(base_wacc + d, 4) for d in (-0.02, -0.01, 0.0, 0.01, 0.02)]
    if growth_range is None:
        g = inputs.terminal_growth
        growth_range = [round(g + d, 4) for d in (-0.010, -0.005, 0.0, 0.005, 0.010)]

    grid: list[list[float | None]] = []
    for r in wacc_range:
        row: list[float | None] = []
        for g in growth_range:
            try:
                row.append(dcf(inputs, wacc_override=r, terminal_growth_override=g)["value_per_share"])
            except ValueError:
                row.append(None)  # r <= g, undefined
        grid.append(row)

    flat = [v for row in grid for v in row if v is not None]
    return {
        "wacc_range": wacc_range,
        "growth_range": growth_range,
        "grid": grid,
        "min_value": min(flat) if flat else None,
        "max_value": max(flat) if flat else None,
    }


# ---------------------------------------------------------------------------
# Comparable multiples
# ---------------------------------------------------------------------------
def _median(xs: list[float]) -> float | None:
    xs = sorted(x for x in xs if x is not None and x == x)  # drop NaN
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def multiples(ev: float, market_cap: float, revenue: float, ebitda: float,
              ebit: float, net_income: float) -> dict[str, float | None]:
    def safe(num: float, den: float) -> float | None:
        return num / den if den and den > 0 else None
    return {
        "ev_sales": safe(ev, revenue),
        "ev_ebitda": safe(ev, ebitda),
        "ev_ebit": safe(ev, ebit),
        "pe": safe(market_cap, net_income),
    }


def comps_valuation(target: dict[str, Any], peers: list[dict[str, Any]]) -> dict[str, Any]:
    """Value the target at peer-median multiples.

    target/peers each: {ticker, ev, market_cap, revenue, ebitda, ebit,
                        net_income, net_debt, shares_diluted, price}
    """
    peer_mults = {p["ticker"]: multiples(
        p["ev"], p["market_cap"], p["revenue"], p["ebitda"], p["ebit"], p["net_income"]
    ) for p in peers}

    medians = {
        k: _median([m[k] for m in peer_mults.values()])
        for k in ("ev_sales", "ev_ebitda", "ev_ebit", "pe")
    }

    implied: dict[str, float | None] = {}
    shares = target["shares_diluted"]
    nd = target["net_debt"]

    if medians["ev_sales"] and target["revenue"] > 0:
        implied["ev_sales"] = (medians["ev_sales"] * target["revenue"] - nd) / shares
    if medians["ev_ebitda"] and target["ebitda"] > 0:
        implied["ev_ebitda"] = (medians["ev_ebitda"] * target["ebitda"] - nd) / shares
    if medians["ev_ebit"] and target["ebit"] > 0:
        implied["ev_ebit"] = (medians["ev_ebit"] * target["ebit"] - nd) / shares
    if medians["pe"] and target["net_income"] > 0:
        implied["pe"] = medians["pe"] * target["net_income"] / shares

    vals = [v for v in implied.values() if v is not None]
    return {
        "target_multiples": multiples(
            target["ev"], target["market_cap"], target["revenue"],
            target["ebitda"], target["ebit"], target["net_income"]
        ),
        "peer_multiples": peer_mults,
        "peer_medians": medians,
        "implied_price_per_share": implied,
        "implied_median": _median(vals),
        "current_price": target["price"],
        "n_peers": len(peers),
    }
