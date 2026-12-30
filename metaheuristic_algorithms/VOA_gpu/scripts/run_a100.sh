#!/usr/bin/env bash
# The GPU part of the study on the A100 VM, unattended. Safe to start again after an interruption:
# finished runs are skipped, and a speed study or profile already present is not repeated.
#
#   scripts/run_a100.sh 2>&1 | tee gpu.log            # inside tmux; ends with "=== ALL DONE"
#   PART=ipop scripts/run_a100.sh                     # only the IPOP-CMA-ES-GPU stages
#   QUICK=1 scripts/run_a100.sh                       # 3 runs x 20,000 FEs: checks the pipeline in minutes
#   PART=speed scripts/run_a100.sh                    # only the six-algorithm speed comparison (~3 h)
#
# Step 2 of the replication (docs/REPRODUCING.md). Any CUDA GPU works; the paper used one A100.
#
# $OUT (results/study) must already hold the CPU reference runs, VOA/ and IPOP-CMA-ES/, made on a
# workstation: they are never run here (PART=ipop needs only IPOP-CMA-ES/, PART=speed none). This script adds, on CUDA:
#   VOA-GPU          float64 and float32, 30/100/1000D, and 30D shifted
#   IPOP-CMA-ES-GPU  float64, 30D (standard and shifted) and 100D
#   scaling/         VOA-GPU speed study (R = 1..256), with VOA timed on this VM's CPU
#   scaling-ipop/    IPOP-CMA-ES-GPU speed study, profile/  batched eigendecomposition timings
#   speed/           the GPU-suitability comparison: VOA, GA, PSO, DE, ABC and IPOP-CMA-ES, each
#                    batched vs. its reference on one core of this VM (~3 h; nothing else may run)
# then REPORT.md, summary.csv and figures/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
[ -f .venv/bin/activate ] || scripts/setup_env.sh   # first time on this machine: venv + torch
# shellcheck disable=SC1091
. .venv/bin/activate

export OUT="${OUT:-results/study}"
[ "${QUICK:-0}" = "1" ] && [[ "$OUT" != *_quick ]] && OUT="${OUT}_quick"   # pairs with QUICK=1 run_cpu_reference.sh
PART="${PART:-all}"          # all | ipop (only the IPOP-CMA-ES stages) | speed (only the speed comparison)
case "$PART" in all|ipop|speed) ;; *) echo "PART must be all, ipop or speed (got: $PART)" >&2; exit 2 ;; esac
REFS=(VOA IPOP-CMA-ES)
[ "$PART" = "ipop" ] && REFS=(IPOP-CMA-ES)
[ "$PART" = "speed" ] && REFS=()             # its references are timed on this machine
for ref in ${REFS[@]+"${REFS[@]}"}; do
  [ -f "$OUT/$ref/runs.jsonl" ] || { echo "missing $OUT/$ref/runs.jsonl (CPU reference runs)" >&2; exit 1; }
done
export VOA_REFERENCE=0 IPOP_REFERENCE=0 IPOP_DIMS=30,100 SHIFTED_DIMS=30 DIMS=30,100,1000

echo "=== tests ($(date '+%F %T'))"
pytest -q

if [ "$PART" = "speed" ]; then
  STAGES=(doctor speed report figures)
elif [ "$PART" = "ipop" ]; then
  STAGES=(doctor ipop)
else
  STAGES=(doctor gpu shifted ipop)
  [ -f "$OUT/scaling/scaling.csv" ] || STAGES+=(scaling)          # scaling.csv: series complete
  [ -f "$OUT/profile/eigh.jsonl" ] || STAGES+=(profile)
fi
if [ "$PART" != "speed" ]; then
  [ -f "$OUT/scaling-ipop/scaling.csv" ] || STAGES+=(ipop-scaling)
  [ "$PART" = "all" ] && STAGES+=(speed)     # skips the algorithms whose speed series is DONE
  STAGES+=(report figures)
fi
mkdir -p "$OUT"
scripts/run_paper_experiments.sh "${STAGES[@]}" 2>&1 | tee -a "$OUT/a100_run.log"
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv > "$OUT/gpu.txt"; fi
echo "=== ALL DONE ($(date '+%F %T')): $OUT"
