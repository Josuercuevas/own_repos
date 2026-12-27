#!/usr/bin/env bash
# Whole GPU study on a cloud GPU VM, unattended. Safe to start again after an interruption
# (finished runs are skipped).
#
#   OUT=results/gcp_a100 nohup scripts/run_gpu_vm.sh > a100.log 2>&1 &
#   tail -f a100.log                                  # follow it; Ctrl-C stops only the tail
#
# Steps: tests -> VOA-GPU on CUDA (float64 + float32, 30/100/1000D and 30D shifted) -> speed study
# (CUDA, R = 1..256) -> REPORT.md, summary.csv, figures. VOA (the original, on the CPU) is not run
# again: its runs are copied from $VOA_FROM, the study done on the Mac, so every GPU is compared
# with the same VOA results. The speed study times VOA itself on this VM's CPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
[ -f .venv/bin/activate ] || scripts/setup_env.sh   # first time on this machine: venv + torch
# shellcheck disable=SC1091
. .venv/bin/activate

export OUT="${OUT:-results/gcp_gpu}"
VOA_FROM="${VOA_FROM:-results/mac_m5pro/VOA}"
mkdir -p "$OUT"
if [ ! -f "$OUT/VOA/runs.jsonl" ]; then
  echo "=== copying VOA runs from $VOA_FROM"
  cp -r "$VOA_FROM" "$OUT/VOA"
fi

echo "=== tests ($(date '+%F %T'))"
pytest -q

scripts/run_paper_experiments.sh doctor gpu shifted 2>&1 | tee -a "$OUT/run.log"
echo "=== scaling ($(date '+%F %T'))"
voa-gpu scaling --out "$OUT" --devices cuda 2>&1 | tee -a "$OUT/scaling.log"
scripts/run_paper_experiments.sh report figures 2>&1 | tee -a "$OUT/run.log"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$OUT/gpu.txt"
echo "=== ALL DONE ($(date '+%F %T')): $OUT"
