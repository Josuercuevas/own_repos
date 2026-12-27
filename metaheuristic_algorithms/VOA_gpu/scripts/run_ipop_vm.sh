#!/usr/bin/env bash
# The IPOP-CMA-ES part of the study on a cloud GPU VM, unattended. Safe to start again after an
# interruption (finished runs are skipped).
#
#   OUT=results/gcp_a100 nohup scripts/run_ipop_vm.sh > ipop.log 2>&1 &
#   tail -f ipop.log                                  # follow it; Ctrl-C stops only the tail
#
# Steps: tests -> IPOP-CMA-ES-GPU on CUDA (float64, 30D standard and shifted) -> its speed study
# (30/100D, R = 1..128) -> eigendecomposition profile -> REPORT.md, summary.csv, figures.
# The CPU reference runs (VOA and IPOP-CMA-ES) are never run here: they come from the Mac
# ($REF_FROM, copied when present) and are merged with the GPU results there. The VOA-GPU sets already in $OUT are kept (finished runs are skipped).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
[ -f .venv/bin/activate ] || scripts/setup_env.sh   # first time on this machine: venv + torch
# shellcheck disable=SC1091
. .venv/bin/activate

export OUT="${OUT:-results/gcp_a100}"
REF_FROM="${REF_FROM:-results/mac_m5pro}"
mkdir -p "$OUT"
for ref in VOA IPOP-CMA-ES; do
  if [ ! -f "$OUT/$ref/runs.jsonl" ] && [ -f "$REF_FROM/$ref/runs.jsonl" ]; then
    echo "=== copying $ref runs from $REF_FROM/$ref"
    cp -r "$REF_FROM/$ref" "$OUT/$ref"
  fi
done
export IPOP_REFERENCE=0   # the NumPy reference runs come from the Mac, never from this VM

echo "=== tests ($(date '+%F %T'))"
pytest -q

scripts/run_paper_experiments.sh doctor ipop ipop-scaling profile report figures 2>&1 | tee -a "$OUT/ipop_run.log"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$OUT/gpu.txt"
echo "=== ALL DONE ($(date '+%F %T')): $OUT"
