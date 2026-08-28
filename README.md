# Verity

**Live demo:** https://huggingface.co/spaces/AbhinavSharma09/Verity

Agentic equity research over SEC filings, built so that **every number in
every memo resolves to a specific XBRL fact in a specific filing — or the
system refuses to write the memo.**

Coverage: the energy-and-compute complex — power generation, grid
infrastructure, the nuclear fuel cycle, and compute.

---

## The design rule

> The LLM never computes a financial figure. It selects facts by `row_id` and
> writes prose. Python does the arithmetic.

This is enforced in code, not in a prompt. The Modeler agent must return the
fact-store `row_id` for every input it proposes. `validate_grounding()` looks
each one up and compares the claimed value against the stored fact. A mismatch
rejects the input; missing inputs abort the valuation; no valuation means no
memo. A model cannot invent a number and have it survive to the output.

## Architecture

```
EDGAR XBRL  ──►  Fact store  ──►  Valuation engine  ──►  Agents  ──►  Memo
(companyfacts)   (DuckDB,         (DCF / comps /       (LangGraph)    (+ audit)
                  point-in-time)   reverse DCF)
                                        ▲
                                        └── deterministic, pytest-covered,
                                            no LLM involvement
```

**Agents (LangGraph):** Filings Analyst → Modeler → *[valuation engine]* →
Bear Critic → Memo Writer.

## Point-in-time correctness

Every fact carries the date it was filed. Two consequences:

- `as_of=` on any query drops facts that were not yet public on that date.
- Restatements resolve to the **earliest-filed** value for a period — what an
  investor actually saw at the time, not what the company later said.

This is what prevents look-ahead bias, and it is a direct consequence of using
XBRL rather than a scraped fundamentals vendor.

## Evaluation

Four metrics, produced by `python -m verity.evaluate`:

| Metric | What it asks |
|---|---|
| **Numeric faithfulness** | Of the numbers in a memo, what share trace to a stored fact or a computed output? |
| **Citation coverage** | What share of cited accessions actually resolve? |
| **Abstention rate** | On questions the filings genuinely cannot answer, how often does it say so? |
| **Grounded vs ungrounded** | Same prompts, fact store on vs off. The delta is the headline result. |

Abstention is scored asymmetrically, because the errors are not equal:
answering an unanswerable question is a **hallucination**; refusing an
answerable one is merely **unhelpful**. Both are reported.

---

## Setup

```bash
pip install -r requirements.txt

# The SEC blocks requests without a descriptive User-Agent.
export SEC_USER_AGENT="Your Name your@email.com"

# Any OpenAI-compatible provider. Groq is the default.
export GROQ_API_KEY="..."
```

## Run

```bash
./run_all.sh                                  # tests → ingest → evaluate
```

Or step by step:

```bash
python -m pytest tests/ -q                    # 62 tests
python -m verity.ingest --all --fresh         # pull EDGAR, print coverage
python -m verity.evaluate --tickers CEG VRT NVDA CCJ
streamlit run app.py
```

## Deploy (Hugging Face Spaces)

```bash
docker build -t verity .
docker run -p 7860:7860 -e GROQ_API_KEY=$GROQ_API_KEY verity
```

Push to a Space with SDK `docker`. Set `GROQ_API_KEY` as a Space secret.
Commit the built `verity.duckdb` so the Space has data without re-ingesting.

---

## Where the resume numbers come from

Nothing here is estimated. Each number is printed by a command you run.

| Number | Command | Where it appears |
|---|---|---|
| Companies covered | `verity.ingest` | Coverage report |
| XBRL facts indexed | `verity.ingest` | Coverage report |
| Distinct filings | `verity.ingest` | Coverage report |
| Numeric faithfulness % | `verity.evaluate` | `RESUME NUMBERS` block |
| Adversarial question count | `verity.evaluate` | `RESUME NUMBERS` block |
| Correct abstention rate % | `verity.evaluate` | `RESUME NUMBERS` block |
| Hallucination rate, grounded vs not | `verity.evaluate` | `RESUME NUMBERS` block |
| Median latency, total tokens | `verity.evaluate` | `RESUME NUMBERS` block |

`verity.evaluate` ends by printing a `RESUME NUMBERS` block. Those are the
figures to use. Do not round them up.

## Known limitations

State these before anyone asks. They are not weaknesses in the work; failing
to name them would be.

- **Coverage is XBRL-only.** Narrative filing text is not yet indexed, so the
  system cannot answer questions about strategy, guidance language, or risk
  factors. That is precisely why the abstention metric matters.
- **Concept aliasing is imperfect.** Companies tag the same economic quantity
  differently. `config.CONCEPT_ALIASES` resolves the common cases; unusual
  filers may map poorly, and the resolved concept is recorded so any mapping
  can be audited.
- **`yfinance` is an unofficial scraper.** It supplies prices only. Every
  fundamental comes from primary SEC filings.
- **The DCF is a driver model, not a three-statement model.** It projects
  revenue, margin, D&A, capex and working capital. It does not model the
  balance sheet forward or handle segment-level detail.
- **WACC circularity is pinned, not iterated.** Reverse DCF holds WACC fixed
  at the value implied by the observed market price. See the docstring in
  `valuation.py`.
- **No backtest.** Point-in-time infrastructure exists; a historical study
  does not. Any claim about predictive performance would be unsupported.
