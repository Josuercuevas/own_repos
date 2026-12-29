#!/usr/bin/env bash
# Step 1 of the replication (docs/REPRODUCING.md): the CPU reference runs, on a multi-core machine.
# Resumable: re-run the same command after an interruption and only the missing runs are executed.
#
#   scripts/run_cpu_reference.sh 2>&1 | tee cpu_reference.log      # ends with "=== CPU REFERENCE DONE"
#   WORKERS=14 scripts/run_cpu_reference.sh                          # choose the number of processes
#   QUICK=1 scripts/run_cpu_reference.sh                             # 3 runs x 20,000 FEs, a few minutes
#
# Writes, into $OUT (default results/study):
#   VOA/          the original VOA (NumPy), one run per process: 30/100/1000D and 30D shifted, 30 runs
#                 per case, 1,890 runs, about 52 core-hours (1000D: about 51 of them)
#   IPOP-CMA-ES/  IPOP-CMA-ES (NumPy): 30D, 30D shifted and 100D, 1,410 runs, about 9 core-hours
#   GA/, PSO/, DE/, ABC/ and GA-GPU-cpu-float64/ etc.: the fixed-population baselines of the
#                 suitability study, reference and batched code (on the CPU), 30D, 30D shifted and
#                 100D, 30 runs per case; their fidelity check (BASELINES=0 skips it)
#
# Every run uses one core (BLAS threads are pinned to 1), so WORKERS processes use WORKERS cores.
# Seeds depend only on SEED, the algorithm, function, dimension and run index: the results are the
# same on any machine and with any number of workers, up to floating-point differences of the BLAS.
# Copy $OUT to the GPU machine afterwards (step 2, scripts/run_a100.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
[ -f .venv/bin/activate ] || scripts/setup_env.sh   # first time: venv + torch + this package
# shellcheck disable=SC1091
. .venv/bin/activate

export OUT="${OUT:-results/study}"
NCPU="$(python -c 'import os; print(os.cpu_count() or 2)')"
export WORKERS="${WORKERS:-$((NCPU > 1 ? NCPU - 1 : 1))}"
export SEED="${SEED:-20261221}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
EXTRA=()
if [ "${QUICK:-0}" = "1" ]; then
  EXTRA=(--runs 3 --max-fes 20000)
  OUT="${OUT}_quick"
fi
ref() {  # ref <algorithm> <dims> [--shifted]
  echo "=== $1 $2 ${3:-} ($(date '+%F %T'))"
  voa-gpu voa --algorithm "$1" --out "$OUT" --dims "$2" --workers "$WORKERS" --seed "$SEED" \
    ${3:+"$3"} ${EXTRA[@]+"${EXTRA[@]}"}
}

echo "=== CPU reference -> $OUT, $WORKERS worker processes ($(date '+%F %T'))"
ref ipop 30
ref ipop 30 --shifted
ref ipop 100
ref voa 30
ref voa 30 --shifted
ref voa 100
ref voa 1000          # the long one: about 3.2 core-hours per function, up to 71 min per run
if [ "${BASELINES:-1}" = "1" ]; then
  echo "=== baselines GA, PSO, DE, ABC: reference and batched on the CPU ($(date '+%F %T'))"
  DEVICE=cpu scripts/run_paper_experiments.sh baselines
fi
echo "=== CPU REFERENCE DONE ($(date '+%F %T')): $OUT"
echo "    progress/time left at any moment: python scripts/status.py $OUT"
