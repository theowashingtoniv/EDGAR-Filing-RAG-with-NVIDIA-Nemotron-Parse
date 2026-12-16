#!/usr/bin/env bash
# Compare chat models as the search planner on the VALIDATION set (never the test set).
# Each model: 66 chat calls + 66 embedding calls. Prints one score line per model.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
OUT="${1:-/tmp}"
MODELS="${MODELS:-nvidia/nemotron-3.5-bolt-e4b nvidia/nemotron-3.5-lightning-30b-a3b qwen/qwen4-35b-a3b nvidia/nemotron-3-ultra-550b-a55b}"
echo "Planner model comparison, validation set (66 questions). Plain search, no planner: 47/66"
for model in $MODELS; do
    start=$(date +%s)
    report=$(PLANNER_MODEL="$model" .venv/bin/python -m src.benchmark --agent --questions benchmarks/validation.json \
        --json "$OUT/planner-${model//\//_}.json" 2>/dev/null)
    found=$(grep "App search" <<<"$report" | grep -oE "[0-9]+/[0-9]+" | head -1)
    failed=$(grep "Planner failed" <<<"$report" | grep -oE "[0-9]+/[0-9]+" | head -1)
    printf "%-42s found %-6s  planner failures %-6s  %4ss\n" "$model" "${found:-?}" "${failed:-0}" "$(( $(date +%s) - start ))"
done
