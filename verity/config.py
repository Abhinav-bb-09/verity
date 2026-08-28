"""Verity configuration.

Everything tunable lives here so the rest of the codebase has no magic numbers.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# SEC EDGAR
# ---------------------------------------------------------------------------
# The SEC REQUIRES a descriptive User-Agent containing a real name and email.
# Requests without one are blocked. Set this before running ingestion.
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Abhinav Sharma abhinav10jb@gmail.com")

SEC_TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_FILING_INDEX_URL = (
    "https://www.sec.gov/Archives/edgar/data/{cik}/{accn_nodash}/{primary_doc}"
)

# SEC fair-access policy: max 10 requests/second. We stay well under.
SEC_RATE_LIMIT_PER_SEC = 6.0

# ---------------------------------------------------------------------------
# Coverage universe: the energy-and-compute complex.
#
# Chosen deliberately to mirror Acephale's disclosed venture thesis
# (Clean Core Thorium Fuel = nuclear fuel cycle; Lake Shore Dynamics = AI/compute).
# Three sleeves so the thematic screener has real structure to work with.
# ---------------------------------------------------------------------------
UNIVERSE: dict[str, list[str]] = {
    "power_generation": ["CEG", "VST", "TLN", "GEV"],
    "grid_infrastructure": ["VRT", "ETN", "PWR"],
    "nuclear_fuel_cycle": ["CCJ", "BWXT"],
    "compute": ["NVDA", "AVGO", "MU"],
}

ALL_TICKERS = [t for sleeve in UNIVERSE.values() for t in sleeve]

# Peer sets for relative valuation. A name is compared against its own sleeve.
def peers_for(ticker: str) -> list[str]:
    for sleeve in UNIVERSE.values():
        if ticker in sleeve:
            return [t for t in sleeve if t != ticker]
    return []


def sleeve_for(ticker: str) -> str | None:
    for name, sleeve in UNIVERSE.items():
        if ticker in sleeve:
            return name
    return None


# ---------------------------------------------------------------------------
# XBRL concept aliasing.
#
# This is the single messiest part of working with EDGAR: companies tag the
# same economic quantity with different us-gaap concepts. We resolve each
# canonical line item against an ordered preference list and record WHICH
# concept actually supplied the number, so the citation stays truthful.
# ---------------------------------------------------------------------------
CONCEPT_ALIASES: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "cost_of_revenue": [
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": [
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ],
    "net_income": [
        "NetIncomeLoss",
        "ProfitLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
    ],
    "depreciation_amortization": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationAndAmortization",
        "Depreciation",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsForCapitalImprovements",
    ],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "short_term_debt": [
        "ShortTermBorrowings",
        "LongTermDebtCurrent",
        "DebtCurrent",
    ],
    "long_term_debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligations",
    ],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "shares_diluted": [
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfSharesOutstandingBasic",
    ],
    "income_tax_expense": ["IncomeTaxExpenseBenefit"],
    "pretax_income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ],
}

# Flow concepts are period measures (revenue, capex). Instant concepts are
# point-in-time balances (cash, debt). This matters for how we key facts.
INSTANT_ITEMS = {
    "cash", "short_term_debt", "long_term_debt", "total_assets",
    "total_liabilities", "stockholders_equity", "current_assets",
    "current_liabilities",
}

# ---------------------------------------------------------------------------
# Valuation defaults. Every one of these is an assumption you must be able to
# defend out loud. They are deliberately conservative and explicitly sourced.
# ---------------------------------------------------------------------------
RISK_FREE_RATE = 0.0425      # ~10Y UST. Update from FRED series DGS10 before your run.
EQUITY_RISK_PREMIUM = 0.045  # Damodaran implied ERP. Update from his site.
DEFAULT_BETA = 1.10
DEFAULT_TAX_RATE = 0.21      # US federal statutory
DEFAULT_COST_OF_DEBT = 0.055
DEFAULT_TERMINAL_GROWTH = 0.025
FORECAST_YEARS = 5

DB_PATH = os.getenv("VERITY_DB", "verity.duckdb")
