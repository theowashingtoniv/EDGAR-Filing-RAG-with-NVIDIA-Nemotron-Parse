#!/usr/bin/env bash
# Build the validation set (other companies), index those filings, and score plain vs agent search on it.
# Costs: SEC requests (free), batched embedding calls for ~6 filings, 1 chat call per question for the agent run.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
CIKS="${CIKS:-320193,18230,21344,78003,104169,19617}"
OUT="${1:-/tmp}"

echo "== 1/4  Build questions from SEC XBRL facts =="
.venv/bin/python -m src.validation --ciks "$CIKS"

echo; echo "== 2/4  Index every page of those filings (free text, batched embeddings) =="
for cik in ${CIKS//,/ }; do .venv/bin/python edgar_rag.py index-text --cik "$cik" | tail -1; done

echo; echo "== 3/4  Plain search (keyword + vector) =="
.venv/bin/python -m src.benchmark --questions benchmarks/validation.json --embed --json "$OUT/val-plain.json" | tail -3

echo; echo "== 4/4  Agent search =="
.venv/bin/python -m src.benchmark --questions benchmarks/validation.json --agent --json "$OUT/val-agent.json" | tail -3
