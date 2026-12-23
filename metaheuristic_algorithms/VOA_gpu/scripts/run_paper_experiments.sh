#!/usr/bin/env bash
# The full GPU-VOA study, resumable: re-run the same command after an interruption.
#
#   scripts/run_paper_experiments.sh                    # every stage
#   scripts/run_paper_experiments.sh gpu report         # only some stages
#   QUICK=1 scripts/run_paper_experiments.sh            # 3 runs x 20,000 FEs: checks the pipeline in minutes
#
# Stages (in this order):
#   doctor     check the machine
#   gpu        batched VOA on the GPU, float64 and float32, dims $DIMS            -> $OUT/voa-cuda-float*/
#   reference  original VOA (savoa, NumPy), one run per CPU process, dims $DIMS  -> $OUT/reference/
#   cpu        batched VOA on the CPU (same code, no GPU), dims $CPU_DIMS         -> $OUT/voa-cpu-float64/
#   scaling    time per run vs. dimension and concurrent runs                     -> $OUT/scaling/
#   report     $OUT/REPORT.md and summary.csv
#
# Environment: OUT (results/paper), DIMS (30,100,1000), CPU_DIMS (30,100), WORKERS (CPU count - 1),
#              DEVICE (cuda), BATCH_RUNS (30), SEED (20261221).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
[ -f .venv/bin/activate ] && . .venv/bin/activate

OUT="${OUT:-results/paper}"
DIMS="${DIMS:-30,100,1000}"
CPU_DIMS="${CPU_DIMS:-30,100}"
DEVICE="${DEVICE:-cuda}"
BATCH_RUNS="${BATCH_RUNS:-30}"
SEED="${SEED:-20261221}"
NCPU="$(python -c 'import os; print(os.cpu_count() or 2)')"
WORKERS="${WORKERS:-$((NCPU > 1 ? NCPU - 1 : 1))}"
ALL="sphere,rosenbrock,schwefel_2_26,schwefel_2_21,schwefel_1_2,schwefel_2_22,ackley,levy,schaffer,griewank,rastrigin,weierstrass,elliptic,different_powers,drop_wave,easom"
# Schwefel 2.22 overflows float64 at 1000D (prod |x_i| ~ 1e1300 at random points) in both
# implementations: the reference harness aborts on it, so it is left out of the 1000D runs.
NO_S222="${ALL/schwefel_2_22,/}"

EXTRA=()
if [ "${QUICK:-0}" = "1" ]; then
  EXTRA=(--runs 3 --max-fes 20000)
  OUT="${OUT}_quick"
fi
STAGES=("$@")
[ $# -eq 0 ] && STAGES=(doctor gpu reference cpu scaling report)

functions_for() { if [ "$1" -ge 1000 ]; then echo "$NO_S222"; else echo "$ALL"; fi; }

for stage in "${STAGES[@]}"; do
  echo "=== $stage ($(date '+%F %T'))"
  case "$stage" in
    doctor)    voa-gpu doctor --device "$DEVICE" ;;
    gpu)       for d in ${DIMS//,/ }; do
                 voa-gpu run --out "$OUT" --dims "$d" --functions "$(functions_for "$d")" --device "$DEVICE" \
                   --dtypes float64,float32 --batch-runs "$BATCH_RUNS" --seed "$SEED" ${EXTRA[@]+"${EXTRA[@]}"}
               done ;;
    reference) for d in ${DIMS//,/ }; do
                 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
                   voa-gpu reference --out "$OUT" --dims "$d" --functions "$(functions_for "$d")" \
                   --workers "$WORKERS" --seed "$SEED" ${EXTRA[@]+"${EXTRA[@]}"}
               done ;;
    cpu)       for d in ${CPU_DIMS//,/ }; do
                 voa-gpu run --out "$OUT" --dims "$d" --functions "$(functions_for "$d")" --device cpu \
                   --dtypes float64 --batch-runs "$BATCH_RUNS" --seed "$SEED" ${EXTRA[@]+"${EXTRA[@]}"}
               done ;;
    scaling)   if [ "${QUICK:-0}" = "1" ]; then
                 voa-gpu scaling --out "$OUT" --devices "$DEVICE" --dims 30,100 --batch-sizes 1,8,32 \
                   --max-fes 20000 --reference-runs 1
               else
                 voa-gpu scaling --out "$OUT" --devices "$DEVICE",cpu
               fi ;;
    report)    voa-gpu report --out "$OUT" ;;
    *)         echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done
echo "=== done: $OUT"
