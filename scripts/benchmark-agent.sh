#!/usr/bin/env bash
# Run the retrieval benchmark with agent search, printing each question as it finishes.
#   scripts/benchmark-agent.sh [results.json] [questions.json]
# Default questions: the TEST set (benchmarks/questions.json). Tune on benchmarks/validation.json instead.
# Costs: 1 chat call + 1 embedding call per question (NVIDIA API, from .env).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
.venv/bin/python -m src.benchmark --agent --questions "${2:-benchmarks/questions.json}" \
    --json "${1:-benchmarks/results-agent.json}"
