#!/usr/bin/env bash
# Verity: full pipeline. Run from the repo root.
set -euo pipefail

: "${SEC_USER_AGENT:?Set SEC_USER_AGENT='Your Name your@email.com' - the SEC blocks requests without it}"
: "${GROQ_API_KEY:?Set GROQ_API_KEY (or VERITY_PROVIDER + the matching key)}"

echo "=== 1/3  Tests ==="
python -m pytest tests/ -q

echo
echo "=== 2/3  Ingest EDGAR ==="
python -m verity.ingest --all --fresh

echo
echo "=== 3/3  Evaluate ==="
python -m verity.evaluate --tickers CEG VRT NVDA CCJ --outdir eval_output

echo
echo "Done. Memos in eval_output/, metrics in eval_output/evaluation_report.json"
