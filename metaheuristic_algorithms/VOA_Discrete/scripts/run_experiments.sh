#!/usr/bin/env bash
# Runs every experiment reported in results/RESULTS.md. Resumable: re-running skips finished runs.
# Usage: scripts/run_experiments.sh [workers]      (requires `pip install -e .`)
set -euo pipefail
cd "$(dirname "$0")/.."
W=${1:-13}
EXP=${DVOA_EXPERIMENT:-dvoa-experiment}
ALL=spv,newton,swap,opt,opt-corrected,newton-mass   # every method except the memory-heavy "tf"
INST=$(python -c "from dvoa.experiments import candidate_instances as c; print(','.join(c(('tsp','cvrp','qap','gap'))))")
NO_A280=$(echo "$INST" | tr ',' '\n' | grep -v '^a280$' | paste -sd, -)
SMALL=$(echo "$INST" | tr ',' '\n' | grep -v -e '^a280$' -e '^bier127$' | paste -sd, -)

# 1) Main grid: 100,000 FEs per run, 50 runs, all methods on the 20 candidate instances.
$EXP run --out results/100k --max-fes 100000 --methods $ALL --instances "$INST" --workers "$W"
$EXP run --out results/100k --max-fes 100000 --methods tf --instances "$NO_A280" --workers "$W"
$EXP run --out results/100k --max-fes 100000 --methods tf --instances a280 --workers 3   # ~6.5 GB per process
$EXP report --out results/100k

# 2) Budget check: 1,000,000 FEs per run (tf only on instances with n <= 76: ~40 min per a280 run).
$EXP run --out results/1M --max-fes 1000000 --methods $ALL --instances "$INST" --workers "$W"
$EXP run --out results/1M --max-fes 1000000 --methods tf --instances "$SMALL" --workers "$W"
$EXP report --out results/1M
