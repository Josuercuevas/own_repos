#!/usr/bin/env bash
# Every stage of the study: fidelity of VOA-GPU, IPOP-CMA-ES-GPU and the batched GA, PSO, DE and ABC
# against their NumPy references, the speed studies, the report and the figures. Resumable: re-run the
# same command after an interruption and only the missing runs are executed.
#
#   scripts/run_paper_experiments.sh                 # every stage
#   scripts/run_paper_experiments.sh gpu report      # only some stages
#   QUICK=1 scripts/run_paper_experiments.sh         # 3 runs x 20,000 FEs: checks the pipeline in minutes
#
# Stages (in this order):
#   doctor   check the machine
#   gpu      VOA-GPU on $DEVICE, float64 and float32, dims $DIMS       -> $OUT/VOA-GPU-cuda-float64/, ...-float32/
#   voa      VOA (original, NumPy), one run per CPU process, dims $DIMS -> $OUT/VOA/
#   shifted  both algorithms on randomly shifted instances, dims $SHIFTED_DIMS (same folders, shifted=true)
#   cpu      VOA-GPU code on the CPU (no GPU), dims $CPU_DIMS            -> $OUT/VOA-GPU-cpu-float64/
#   scaling  time per run vs. dimension and number of concurrent runs   -> $OUT/scaling/
#   ipop     IPOP-CMA-ES-GPU on $DEVICE (float64) and IPOP-CMA-ES (NumPy), dims $IPOP_DIMS,
#            standard and shifted                                      -> $OUT/IPOP-CMA-ES-GPU-cuda-float64/, $OUT/IPOP-CMA-ES/
#   ipop-scaling  the speed study of IPOP-CMA-ES-GPU, dims 30,100      -> $OUT/scaling-ipop/
#   profile  time of the batched eigendecomposition vs. batch and dimension -> $OUT/profile/eigh.jsonl
#   baselines  fidelity of the batched GA, PSO, DE and ABC against their NumPy references, dims
#            $BASELINE_DIMS (default 30,100) and shifted at $SHIFTED_DIMS; the batched code runs on
#            $BASELINE_DEVICE (default $DEVICE)                 -> $OUT/GA/, $OUT/GA-GPU-<device>-float64/, ...
#   speed    GPU-suitability comparison: VOA, GA, PSO, DE, ABC, IPOP-CMA-ES, each batched vs. its
#            reference on one core, same grid, float64, dims 30,100,1000 (IPOP-CMA-ES: $IPOP_SPEED_DIMS)
#            -> $OUT/speed/scaling*/   Run it on an otherwise idle machine.
#   report   $OUT/REPORT.md and summary.csv
#   figures  $OUT/figures/*.pdf|png
#
# Environment: OUT (results/study), DIMS (30,100,1000), SHIFTED_DIMS (30), CPU_DIMS (30,100),
#              WORKERS (CPU count - 1), DEVICE (cuda), BATCH_RUNS (30), SEED (20261221),
#              SCALING_DEVICES ($DEVICE; e.g. cuda,cpu adds the batched code on the CPU),
#              IPOP_DIMS (30,100), IPOP_REFERENCE / VOA_REFERENCE (1; 0 skips the NumPy reference runs
#              of the ipop / shifted stages, e.g. on a GPU VM that gets them from the CPU study),
#              IPOP_SCALING_FES (100000), BASELINE_DIMS (30,100), BASELINE_DEVICE ($DEVICE),
#              IPOP_SPEED_DIMS (30,100; add 1000 to time IPOP-CMA-ES at 1000D in the speed stage, which
#              the paper does not do: about a day on an A100, limited to R <= 30 by memory),
#              QUICK (0; 1 = 3 runs x 20,000 FEs into ${OUT}_quick).
#
# Cost of the voa stage (one CPU core per run, Apple M5 Pro): about 0.01 / 0.07 / 3.2 core-hours per
# function at 30 / 100 / 1000D for 30 runs, 52.5 core-hours in all; about 4 hours with 14 workers
# (all of step 1, with IPOP-CMA-ES and the baselines: about 5 hours).
# IPOP-CMA-ES (NumPy) needs about 9 core-hours in all (30D, 30D shifted, 100D).
# Step-by-step replication of the paper: docs/REPRODUCING.md.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
# shellcheck disable=SC1091
[ -f .venv/bin/activate ] && . .venv/bin/activate

OUT="${OUT:-results/study}"
DIMS="${DIMS:-30,100,1000}"
SHIFTED_DIMS="${SHIFTED_DIMS:-30}"
CPU_DIMS="${CPU_DIMS:-30,100}"
IPOP_DIMS="${IPOP_DIMS:-30,100}"
BASELINE_DIMS="${BASELINE_DIMS:-30,100}"
IPOP_SPEED_DIMS="${IPOP_SPEED_DIMS:-30,100}"
DEVICE="${DEVICE:-cuda}"
BATCH_RUNS="${BATCH_RUNS:-30}"
SEED="${SEED:-20261221}"
NCPU="$(python -c 'import os; print(os.cpu_count() or 2)')"
WORKERS="${WORKERS:-$((NCPU > 1 ? NCPU - 1 : 1))}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1  # one thread per process

EXTRA=()
if [ "${QUICK:-0}" = "1" ]; then
  EXTRA=(--runs 3 --max-fes 20000)
  [[ "$OUT" == *_quick ]] || OUT="${OUT}_quick"
fi
STAGES=("$@")
[ $# -eq 0 ] && STAGES=(doctor gpu voa shifted cpu scaling ipop ipop-scaling profile baselines speed report figures)

gpu() {  # gpu <dims> [more args]: VOA-GPU on $DEVICE, both precisions
  voa-gpu gpu --out "$OUT" --dims "$1" --device "$DEVICE" --dtypes float64,float32 \
    --batch-runs "$BATCH_RUNS" --seed "$SEED" "${@:2}" ${EXTRA[@]+"${EXTRA[@]}"}
}
voa() {  # voa <dims> [more args]: VOA, one run per process
  voa-gpu voa --out "$OUT" --dims "$1" --workers "$WORKERS" --seed "$SEED" "${@:2}" ${EXTRA[@]+"${EXTRA[@]}"}
}

for stage in "${STAGES[@]}"; do
  echo "=== $stage ($(date '+%F %T'))"
  case "$stage" in
    doctor)  voa-gpu doctor --device "$DEVICE" ;;
    gpu)     for d in ${DIMS//,/ }; do gpu "$d"; done ;;
    voa)     for d in ${DIMS//,/ }; do voa "$d"; done ;;
    shifted) for d in ${SHIFTED_DIMS//,/ }; do
               gpu "$d" --shifted
               [ "${VOA_REFERENCE:-1}" = "1" ] && voa "$d" --shifted
             done ;;
    cpu)     for d in ${CPU_DIMS//,/ }; do
               voa-gpu gpu --out "$OUT" --dims "$d" --device cpu --dtypes float64 --batch-runs 6 \
                 --workers "$WORKERS" --seed "$SEED" ${EXTRA[@]+"${EXTRA[@]}"}
             done ;;
    ipop)    for d in ${IPOP_DIMS//,/ }; do
               variants=("")   # shifted instances only at the dimensions of the shifted study
               [[ ",$SHIFTED_DIMS," == *",$d,"* ]] && variants+=(--shifted)
               for sh in "${variants[@]}"; do
                 voa-gpu gpu --algorithm ipop --out "$OUT" --dims "$d" --device "$DEVICE" --dtypes float64 \
                   --batch-runs "$BATCH_RUNS" --seed "$SEED" $sh ${EXTRA[@]+"${EXTRA[@]}"}
                 if [ "${IPOP_REFERENCE:-1}" = "1" ]; then
                   voa-gpu voa --algorithm ipop --out "$OUT" --dims "$d" --workers "$WORKERS" --seed "$SEED" \
                     $sh ${EXTRA[@]+"${EXTRA[@]}"}
                 fi
               done
             done ;;
    ipop-scaling)
             # scaling.csv is written when the series is complete; a partial series is measured again
             if [ -f "$OUT/scaling-ipop/scaling.csv" ]; then echo "  ipop-scaling: done"; continue; fi
             rm -f "$OUT/scaling-ipop/scaling.jsonl"
             if [ "${QUICK:-0}" = "1" ]; then
               voa-gpu scaling --algorithm ipop --out "$OUT" --devices "$DEVICE" --dtypes float64 \
                 --functions sphere --dims 30,100 --batch-sizes 1,30 --max-fes 20000 --voa-runs 1
             else
               voa-gpu scaling --algorithm ipop --out "$OUT" --devices "$DEVICE" --dtypes float64 \
                 --functions sphere,rastrigin --dims 30,100 --batch-sizes 1,4,16,30,64,128 \
                 --max-fes "${IPOP_SCALING_FES:-100000}" --voa-runs 1
             fi ;;
    profile) python scripts/profile_eigh.py --out "$OUT/profile" --device "$DEVICE" ;;
    baselines)
             bdev="${BASELINE_DEVICE:-$DEVICE}"
             for a in ga pso de abc; do
               for d in ${BASELINE_DIMS//,/ }; do
                 variants=("")
                 [[ ",$SHIFTED_DIMS," == *",$d,"* ]] && variants+=(--shifted)
                 for sh in "${variants[@]}"; do
                   wk=1; [[ "$bdev" == cpu ]] && wk="$WORKERS"     # the batched code on CPU cores
                   voa-gpu gpu --algorithm "$a" --out "$OUT" --dims "$d" --device "$bdev" --dtypes float64 \
                     --batch-runs "$BATCH_RUNS" --workers "$wk" --seed "$SEED" $sh ${EXTRA[@]+"${EXTRA[@]}"}
                   voa-gpu voa --algorithm "$a" --out "$OUT" --dims "$d" --workers "$WORKERS" --seed "$SEED" \
                     $sh ${EXTRA[@]+"${EXTRA[@]}"}
                 done
               done
             done ;;
    speed)   # The GPU-suitability comparison: every algorithm's batched version against its reference,
             # one session, one grid, references timed on one core of this machine. Run it on an
             # otherwise idle machine: concurrent work would distort the timings.
             for a in voa ga pso de abc ipop; do
               folder="$OUT/speed/scaling"; [ "$a" = voa ] || folder="$OUT/speed/scaling-$a"
               [ -f "$folder/DONE" ] && { echo "  $a: done"; continue; }
               rm -f "$folder/scaling.jsonl"            # an interrupted series is measured again
               dims=30,100,1000; [ "$a" = ipop ] && dims="$IPOP_SPEED_DIMS"   # full-covariance CMA-ES
               if [ "${QUICK:-0}" = "1" ]; then
                 voa-gpu scaling --algorithm "$a" --out "$OUT/speed" --devices "$DEVICE" --dtypes float64 \
                   --functions sphere --dims 30 --batch-sizes 1,30 --max-fes 20000 --voa-runs 1
               else
                 voa-gpu scaling --algorithm "$a" --out "$OUT/speed" --devices "$DEVICE" --dtypes float64 \
                   --functions sphere,rastrigin,griewank,weierstrass --dims "$dims" \
                   --batch-sizes 1,4,16,30,64,128,256 --max-fes 200000 --voa-runs 3
               fi
               touch "$folder/DONE"
             done ;;
    scaling) # scaling.csv is written when the series is complete; a partial series is measured again
             if [ -f "$OUT/scaling/scaling.csv" ]; then echo "  scaling: done"; continue; fi
             rm -f "$OUT/scaling/scaling.jsonl"
             if [ "${QUICK:-0}" = "1" ]; then
               voa-gpu scaling --out "$OUT" --devices "$DEVICE" --dims 30,100 --batch-sizes 1,8,32 \
                 --max-fes 20000 --voa-runs 1
             else
               voa-gpu scaling --out "$OUT" --devices "${SCALING_DEVICES:-$DEVICE}"
             fi ;;
    report)  voa-gpu report --out "$OUT" ;;
    figures) voa-gpu figures --out "$OUT" ;;
    *)       echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done
echo "=== done: $OUT"
