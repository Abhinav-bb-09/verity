"""Ingestion: EDGAR -> fact store.

Run:  python -m verity.ingest --all
      python -m verity.ingest --tickers CEG VST --fresh

Prints a coverage report at the end. The numbers it prints are the ones you
put on your resume -- they come from your run, not from anyone's estimate.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date

from . import config
from .edgar import SECClient, normalize_company_facts, normalize_submissions
from .factstore import FactStore


def ingest_ticker(client: SECClient, store: FactStore, ticker: str,
                  cik: int, fresh: bool = False) -> dict:
    if fresh:
        store.clear_ticker(ticker)

    facts_payload = client.company_facts(cik)
    facts = list(normalize_company_facts(ticker, cik, facts_payload))
    n_facts = store.insert_facts(facts)

    subs_payload = client.submissions(cik)
    filing_rows = normalize_submissions(ticker, cik, subs_payload)
    # Keep only the periodic and current reports we care about.
    filing_rows = [r for r in filing_rows if r["form"] in
                   ("10-K", "10-Q", "8-K", "10-K/A", "10-Q/A")]
    n_filings = store.insert_filings(filing_rows)

    return {
        "ticker": ticker,
        "cik": cik,
        "entity": facts_payload.get("entityName", ""),
        "facts": n_facts,
        "filings": n_filings,
    }


def fetch_market_data(store: FactStore, tickers: list[str]) -> int:
    """Prices and share counts via yfinance.

    yfinance is an unofficial scraper of Yahoo Finance. It is fine for a
    project; it is not a source you would rely on professionally, and you
    should say so rather than be caught by it. Everything else in this system
    comes from primary SEC filings.
    """
    try:
        import yfinance as yf
    except ImportError:
        print("  yfinance not installed; skipping market data.", file=sys.stderr)
        print("  Install with: pip install yfinance", file=sys.stderr)
        return 0

    ok = 0
    today = date.today().isoformat()
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            hist = tk.history(period="5d")
            if hist.empty:
                print(f"  {t}: no price history", file=sys.stderr)
                continue
            price = float(hist["Close"].iloc[-1])

            # Prefer the diluted share count from the filings we already hold;
            # fall back to yfinance only if XBRL did not supply one.
            shares_ref = store.latest(t, "shares_diluted")
            if shares_ref and shares_ref.value > 0:
                shares = shares_ref.value
                src = f"XBRL {shares_ref.accession}"
            else:
                shares = float(tk.info.get("sharesOutstanding") or 0)
                src = "yfinance"
            if shares <= 0:
                print(f"  {t}: no share count", file=sys.stderr)
                continue

            store.set_market_data(t, price, shares, today, source=src)
            ok += 1
            print(f"  {t}: ${price:,.2f} x {shares/1e6:,.1f}M sh  (shares: {src})")
        except Exception as exc:  # noqa: BLE001
            print(f"  {t}: market data failed -- {exc}", file=sys.stderr)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest SEC EDGAR data into the Verity fact store")
    ap.add_argument("--tickers", nargs="*", help="Tickers to ingest (default: full universe)")
    ap.add_argument("--all", action="store_true", help="Ingest the whole configured universe")
    ap.add_argument("--fresh", action="store_true", help="Delete existing rows for these tickers first")
    ap.add_argument("--no-market", action="store_true", help="Skip yfinance price fetch")
    ap.add_argument("--db", default=None, help="DuckDB path")
    args = ap.parse_args()

    tickers = args.tickers or (config.ALL_TICKERS if args.all else None)
    if not tickers:
        ap.error("pass --all or --tickers")

    if "your.email" in config.SEC_USER_AGENT or "@" not in config.SEC_USER_AGENT:
        print("ERROR: set a real SEC_USER_AGENT (name + email). The SEC blocks "
              "requests without one.", file=sys.stderr)
        return 1

    client = SECClient()
    store = FactStore(args.db)

    print(f"Resolving CIKs for {len(tickers)} tickers...")
    tmap = client.ticker_map()
    missing = [t for t in tickers if t.upper() not in tmap]
    if missing:
        print(f"  WARNING: not found in SEC ticker map: {missing}", file=sys.stderr)

    results = []
    for t in tickers:
        t = t.upper()
        if t not in tmap:
            continue
        try:
            r = ingest_ticker(client, store, t, tmap[t], fresh=args.fresh)
            results.append(r)
            print(f"  {t:6s} {r['entity'][:38]:40s} {r['facts']:>7,} facts  {r['filings']:>5,} filings")
        except Exception as exc:  # noqa: BLE001
            print(f"  {t:6s} FAILED: {exc}", file=sys.stderr)

    if not args.no_market:
        print("\nFetching market data...")
        fetch_market_data(store, [r["ticker"] for r in results])

    # -- coverage report: these are your resume numbers --------------------
    print("\n" + "=" * 78)
    print("COVERAGE REPORT  (record these -- they go on your resume)")
    print("=" * 78)
    s = store.stats()
    for k, v in s.items():
        label = k.replace("_", " ").title()
        print(f"  {label:24s} {v:,}" if isinstance(v, int) else f"  {label:24s} {v}")

    print(f"\n  {'Ticker':8s}{'Facts':>10s}{'Items':>8s}{'Filings':>10s}  Period range")
    for row in store.coverage_by_ticker():
        print(f"  {row[0]:8s}{row[1]:>10,}{row[2]:>8}{row[3]:>10,}  {row[4]} -> {row[5]}")

    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
