"""SEC EDGAR client.

Pulls XBRL company facts and filing indices, and normalizes them into flat fact
rows carrying the accession number and filing date. The filing date is what
makes the store point-in-time correct: a fact is only knowable after it was
filed, so any historical analysis must filter on filed_date <= as_of.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Iterator

import requests

from . import config


# ---------------------------------------------------------------------------
# Rate-limited session
# ---------------------------------------------------------------------------
class SECClient:
    def __init__(self, user_agent: str | None = None, rate_limit: float | None = None):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent or config.SEC_USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
        })
        self.min_interval = 1.0 / (rate_limit or config.SEC_RATE_LIMIT_PER_SEC)
        self._last_call = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()

    def get_json(self, url: str, retries: int = 3) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(retries):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=30)
                if resp.status_code == 404:
                    raise FileNotFoundError(f"404 from SEC: {url}")
                resp.raise_for_status()
                return resp.json()
            except FileNotFoundError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"SEC request failed after {retries} tries: {url}") from last_err

    # -- endpoints ---------------------------------------------------------
    def ticker_map(self) -> dict[str, int]:
        """Return {TICKER: cik_int}."""
        raw = self.get_json(config.SEC_TICKER_MAP_URL)
        return {row["ticker"].upper(): int(row["cik_str"]) for row in raw.values()}

    def company_facts(self, cik: int) -> dict[str, Any]:
        return self.get_json(config.SEC_COMPANYFACTS_URL.format(cik=cik))

    def submissions(self, cik: int) -> dict[str, Any]:
        return self.get_json(config.SEC_SUBMISSIONS_URL.format(cik=cik))


# ---------------------------------------------------------------------------
# Normalized fact row -- the atomic unit of the fact store
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fact:
    ticker: str
    cik: int
    concept: str          # raw us-gaap concept, e.g. "OperatingIncomeLoss"
    item: str | None      # canonical name, e.g. "operating_income" (None if unmapped)
    taxonomy: str         # "us-gaap" / "dei" / etc
    unit: str             # "USD", "shares", ...
    value: float
    period_start: str | None
    period_end: str
    fy: int | None
    fp: str | None        # "FY", "Q1", ...
    form: str             # "10-K", "10-Q", "8-K"
    accession: str
    filed_date: str       # ISO date. THIS is what makes the store point-in-time.
    frame: str | None

    @property
    def filing_url(self) -> str:
        accn = self.accession.replace("-", "")
        return (
            f"https://www.sec.gov/Archives/edgar/data/{self.cik}/{accn}/"
            f"{self.accession}-index.htm"
        )

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["filing_url"] = self.filing_url
        return d


def _reverse_alias_map() -> dict[str, str]:
    """{us-gaap concept -> canonical item name}"""
    out: dict[str, str] = {}
    for item, concepts in config.CONCEPT_ALIASES.items():
        for c in concepts:
            # First mapping wins; aliases are ordered by preference.
            out.setdefault(c, item)
    return out


REVERSE_ALIASES = _reverse_alias_map()


def normalize_company_facts(
    ticker: str,
    cik: int,
    payload: dict[str, Any],
    keep_unmapped: bool = False,
) -> Iterator[Fact]:
    """Flatten the companyfacts JSON into Fact rows.

    EDGAR nests as: facts -> taxonomy -> concept -> units -> unit -> [entries].
    Each entry carries accn (accession) and filed, which we preserve verbatim.
    """
    facts = payload.get("facts", {})
    for taxonomy, concepts in facts.items():
        for concept, body in concepts.items():
            item = REVERSE_ALIASES.get(concept)
            if item is None and not keep_unmapped:
                continue
            for unit, entries in body.get("units", {}).items():
                for e in entries:
                    val = e.get("val")
                    end = e.get("end")
                    accn = e.get("accn")
                    filed = e.get("filed")
                    if val is None or end is None or accn is None or filed is None:
                        continue
                    try:
                        val = float(val)
                    except (TypeError, ValueError):
                        continue
                    yield Fact(
                        ticker=ticker,
                        cik=cik,
                        concept=concept,
                        item=item,
                        taxonomy=taxonomy,
                        unit=unit,
                        value=val,
                        period_start=e.get("start"),
                        period_end=end,
                        fy=e.get("fy"),
                        fp=e.get("fp"),
                        form=e.get("form", ""),
                        accession=accn,
                        filed_date=filed,
                        frame=e.get("frame"),
                    )


def normalize_submissions(ticker: str, cik: int, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the 'recent' filings block into filing rows."""
    recent = payload.get("filings", {}).get("recent", {})
    n = len(recent.get("accessionNumber", []))
    rows = []
    for i in range(n):
        accn = recent["accessionNumber"][i]
        rows.append({
            "ticker": ticker,
            "cik": cik,
            "accession": accn,
            "form": recent["form"][i],
            "filed_date": recent["filingDate"][i],
            "report_date": recent.get("reportDate", [None] * n)[i],
            "primary_document": recent.get("primaryDocument", [None] * n)[i],
            "description": recent.get("primaryDocDescription", [None] * n)[i],
            "filing_url": (
                f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                f"{accn.replace('-', '')}/{recent.get('primaryDocument', [''] * n)[i]}"
            ),
        })
    return rows


def save_raw(payload: dict[str, Any], path: str) -> None:
    with open(path, "w") as fh:
        json.dump(payload, fh)
