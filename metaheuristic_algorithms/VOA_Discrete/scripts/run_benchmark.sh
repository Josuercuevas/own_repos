#!/usr/bin/env bash
# Final evaluation of docs/PROTOCOL.md: tuning, test suite, held-out suite, reports and figures.
# Usage: scripts/run_benchmark.sh [workers]   (resumable: re-run to continue after an interruption)
set -euo pipefail
W="${1:-4}"
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # one thread per worker process
dvoa-bench tune    --out results/tuning --workers "$W"
dvoa-bench run     --out results/main    --suite test    --params results/tuning/tuned.json --workers "$W"
dvoa-bench run     --out results/heldout --suite heldout --params results/tuning/tuned.json --workers "$W" \
                   --algorithms dvoa,ils,ma,mls
for d in results/main results/heldout; do
  dvoa-bench report  --out "$d"
  dvoa-bench figures --out "$d"
done
