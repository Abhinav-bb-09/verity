"""The fact store.

Design rule that the whole project rests on:

    The LLM never computes a financial figure. It selects facts by row_id and
    writes prose. Python does the arithmetic. Every number that reaches a memo
    is therefore traceable to (accession, filed_date, filing_url).

Point-in-time correctness: every fact carries the date it was filed. Any query
can be restricted with as_of=..., which drops facts that were not yet public.
Restatements are handled by preferring the EARLIEST filing that reported a
given (item, period) -- that is what an investor would actually have seen.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import duckdb

from . import config
from .edgar import Fact

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    row_id        BIGINT PRIMARY KEY,
    ticker        VARCHAR NOT NULL,
    cik           BIGINT  NOT NULL,
    concept       VARCHAR NOT NULL,
    item          VARCHAR,
    taxonomy      VARCHAR,
    unit          VARCHAR,
    value         DOUBLE  NOT NULL,
    period_start  DATE,
    period_end    DATE    NOT NULL,
    fy            INTEGER,
    fp            VARCHAR,
    form          VARCHAR,
    accession     VARCHAR NOT NULL,
    filed_date    DATE    NOT NULL,
    frame         VARCHAR,
    filing_url    VARCHAR
);

CREATE TABLE IF NOT EXISTS filings (
    ticker           VARCHAR,
    cik              BIGINT,
    accession        VARCHAR,
    form             VARCHAR,
    filed_date       DATE,
    report_date      DATE,
    primary_document VARCHAR,
    description      VARCHAR,
    filing_url       VARCHAR
);

CREATE TABLE IF NOT EXISTS market_data (
    ticker      VARCHAR PRIMARY KEY,
    price       DOUBLE,
    shares_out  DOUBLE,
    as_of       DATE,
    source      VARCHAR
);
"""


@dataclass(frozen=True)
class FactRef:
    """A resolved fact plus everything needed to cite it."""
    row_id: int
    ticker: str
    item: str
    concept: str
    value: float
    unit: str
    period_end: str
    fy: int | None
    fp: str | None
    form: str
    accession: str
    filed_date: str
    filing_url: str

    def citation(self) -> str:
        return f"[{self.ticker} {self.item} {self.period_end} | {self.form} {self.accession}]"


class FactStore:
    def __init__(self, path: str | None = None):
        self.path = path or config.DB_PATH
        self.con = duckdb.connect(self.path)
        self.con.execute(SCHEMA)
        self._ensure_seq()

    def _ensure_seq(self) -> None:
        row = self.con.execute("SELECT COALESCE(MAX(row_id), 0) FROM facts").fetchone()
        self._next_id = int(row[0]) + 1 if row else 1

    def close(self) -> None:
        self.con.close()

    # -- writes ------------------------------------------------------------
    def insert_facts(self, facts: Iterable[Fact]) -> int:
        rows = []
        for f in facts:
            rows.append((
                self._next_id, f.ticker, f.cik, f.concept, f.item, f.taxonomy,
                f.unit, f.value, f.period_start, f.period_end, f.fy, f.fp,
                f.form, f.accession, f.filed_date, f.frame, f.filing_url,
            ))
            self._next_id += 1
        if not rows:
            return 0
        self.con.executemany(
            "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows
        )
        return len(rows)

    def insert_filings(self, rows: Sequence[dict[str, Any]]) -> int:
        if not rows:
            return 0
        payload = [
            (r["ticker"], r["cik"], r["accession"], r["form"], r["filed_date"],
             r["report_date"], r["primary_document"], r["description"], r["filing_url"])
            for r in rows
        ]
        self.con.executemany("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?)", payload)
        return len(payload)

    def set_market_data(self, ticker: str, price: float, shares_out: float,
                        as_of: str, source: str = "yfinance") -> None:
        self.con.execute("DELETE FROM market_data WHERE ticker = ?", [ticker])
        self.con.execute(
            "INSERT INTO market_data VALUES (?,?,?,?,?)",
            [ticker, price, shares_out, as_of, source],
        )

    def clear_ticker(self, ticker: str) -> None:
        self.con.execute("DELETE FROM facts WHERE ticker = ?", [ticker])
        self.con.execute("DELETE FROM filings WHERE ticker = ?", [ticker])

    # -- reads -------------------------------------------------------------
    def annual_series(self, ticker: str, item: str, as_of: str | None = None,
                      limit: int = 8) -> list[FactRef]:
        """Annual (FY, 10-K) values for one canonical item, newest first.

        Restatement policy: for each fiscal period we keep the EARLIEST-filed
        value, i.e. what was actually reported at the time. This is the
        conservative choice and it is what prevents look-ahead bias.
        """
        sql = """
        WITH candidates AS (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY period_end
                ORDER BY filed_date ASC, row_id ASC
            ) AS rn
            FROM facts
            WHERE ticker = ? AND item = ? AND fp = 'FY' AND form = '10-K'
              AND unit IN ('USD', 'shares')
              {as_of_clause}
        )
        SELECT row_id, ticker, item, concept, value, unit,
               CAST(period_end AS VARCHAR), fy, fp, form, accession,
               CAST(filed_date AS VARCHAR), filing_url
        FROM candidates WHERE rn = 1
        ORDER BY period_end DESC
        LIMIT ?
        """
        params: list[Any] = [ticker, item]
        clause = ""
        if as_of:
            clause = "AND filed_date <= ?"
            params.append(as_of)
        params.append(limit)
        rows = self.con.execute(sql.format(as_of_clause=clause), params).fetchall()
        return [FactRef(*r) for r in rows]

    def latest(self, ticker: str, item: str, as_of: str | None = None) -> FactRef | None:
        """Most recent value of an item from any form (10-K or 10-Q)."""
        sql = """
        SELECT row_id, ticker, item, concept, value, unit,
               CAST(period_end AS VARCHAR), fy, fp, form, accession,
               CAST(filed_date AS VARCHAR), filing_url
        FROM facts
        WHERE ticker = ? AND item = ? AND unit IN ('USD','shares')
          {as_of_clause}
        ORDER BY period_end DESC, filed_date ASC
        LIMIT 1
        """
        params: list[Any] = [ticker, item]
        clause = ""
        if as_of:
            clause = "AND filed_date <= ?"
            params.append(as_of)
        row = self.con.execute(sql.format(as_of_clause=clause), params).fetchone()
        return FactRef(*row) if row else None

    def get_row(self, row_id: int) -> FactRef | None:
        row = self.con.execute("""
            SELECT row_id, ticker, item, concept, value, unit,
                   CAST(period_end AS VARCHAR), fy, fp, form, accession,
                   CAST(filed_date AS VARCHAR), filing_url
            FROM facts WHERE row_id = ?
        """, [row_id]).fetchone()
        return FactRef(*row) if row else None

    def market_data(self, ticker: str) -> dict[str, Any] | None:
        row = self.con.execute(
            "SELECT ticker, price, shares_out, CAST(as_of AS VARCHAR), source "
            "FROM market_data WHERE ticker = ?", [ticker]
        ).fetchone()
        if not row:
            return None
        return dict(zip(["ticker", "price", "shares_out", "as_of", "source"], row))

    # -- stats (these become resume metrics) -------------------------------
    def stats(self) -> dict[str, Any]:
        q = self.con.execute
        return {
            "total_facts": q("SELECT COUNT(*) FROM facts").fetchone()[0],
            "mapped_facts": q("SELECT COUNT(*) FROM facts WHERE item IS NOT NULL").fetchone()[0],
            "distinct_concepts": q("SELECT COUNT(DISTINCT concept) FROM facts").fetchone()[0],
            "companies": q("SELECT COUNT(DISTINCT ticker) FROM facts").fetchone()[0],
            "filings_indexed": q("SELECT COUNT(*) FROM filings").fetchone()[0],
            "distinct_accessions": q("SELECT COUNT(DISTINCT accession) FROM facts").fetchone()[0],
            "earliest_period": q("SELECT MIN(period_end) FROM facts").fetchone()[0],
            "latest_period": q("SELECT MAX(period_end) FROM facts").fetchone()[0],
        }

    def coverage_by_ticker(self) -> list[tuple]:
        return self.con.execute("""
            SELECT ticker,
                   COUNT(*) AS facts,
                   COUNT(DISTINCT item) AS items,
                   COUNT(DISTINCT accession) AS filings,
                   MIN(period_end) AS first_period,
                   MAX(period_end) AS last_period
            FROM facts GROUP BY ticker ORDER BY ticker
        """).fetchall()
