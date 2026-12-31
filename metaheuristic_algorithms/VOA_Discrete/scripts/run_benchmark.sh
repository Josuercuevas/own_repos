#!/usr/bin/env bash
# Complete experiment of docs/PROTOCOL.md:
#   1. tuning of every algorithm (equal grids) on the tuning instances
#   2. main comparison: DVOA and the five baselines on the test suite (30 runs)
#   3. ablation: DVOA and its seven component variants on the ablation suite (30 runs)
#   4. held-out suite: DVOA and the baselines (30 runs)
#   5. specialised solvers (HGS-CVRP, LKH) on the CVRP and TSP instances (scripts/sota)
#   6. reports and figures
# Usage: scripts/run_benchmark.sh [workers]
# Resumable: every finished run is stored at once; re-run the script to continue after an
# interruption (finished runs are skipped).
set -euo pipefail
W="${1:-4}"
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # one thread per worker process
P=results/tuning/tuned.json
ABL=dvoa,dvoa-nocoinf,dvoa-noadapt,dvoa-noimmune,dvoa-noint,dvoa-nobasin,dvoa-nodrift,dvoa-nors
dvoa-bench tune --out results/tuning --workers "$W"
dvoa-bench run  --out results/main     --suite test     --params "$P" --workers "$W"
dvoa-bench run  --out results/ablation --suite ablation --params "$P" --workers "$W" --algorithms "$ABL"
dvoa-bench run  --out results/heldout  --suite heldout  --params "$P" --workers "$W"
if [ -x external/hgs/hgs ] || [ "${BUILD_SOTA:-0}" = 1 ]; then
  [ -x external/hgs/hgs ] || scripts/sota/build.sh
  python scripts/sota/run_sota.py --results results/main results/heldout --out results/sota --workers "$W"
fi
for d in results/main results/ablation results/heldout; do
  dvoa-bench report  --out "$d"
  dvoa-bench figures --out "$d"
done
