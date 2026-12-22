#!/usr/bin/env bash
# Full benchmark of docs/PROTOCOL.md: tuning, comparison on the test instances, report.
# Usage: scripts/run_benchmark.sh [workers]   (resumable: re-run to continue after an interruption)
set -euo pipefail
W="${1:-4}"
cd "$(dirname "$0")/.."
dvoa-bench tune   --out results/tuning --workers "$W"
dvoa-bench run    --out results/main --params results/tuning/tuned.json --workers "$W"
dvoa-bench report --out results/main
