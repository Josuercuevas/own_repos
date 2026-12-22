#!/usr/bin/env bash
# Re-runs every experiment reported in results/RESULTS.md.
# Usage: scripts/reproduce_all.sh [workers]      (run from the VOA_SelfAdaptive folder,
#        with the package installed: pip install -e ".[dev]")
# Approximate cost on 14 cores: 30D ~5 min, 100D ~15 min, 1000D ~3-4 h.
set -euo pipefail
W="${1:-$(( $(getconf _NPROCESSORS_ONLN) - 1 ))}"
EXP="${SAVOA_EXPERIMENT:-savoa-experiment}"

# Table 5.3 protocol (30D, 1e6 FEs, 30 runs) + origin-bias check on the same functions
"$EXP" run --dims 30 --workers "$W" --out results/30D
"$EXP" run --dims 30 --shifted --algorithms savoa,voa --workers "$W" --out results/30D
"$EXP" report --out results/30D

# Sensitivity of SaVOA to the points the dissertation leaves open (30D, 10 runs)
"$EXP" run --dims 30 --runs 10 --workers "$W" --out results/30D_sensitivity --algorithms \
  "savoa,savoa[growth_reset=immediate],savoa[initial_delta=0.1],savoa[population_reset_size=50],savoa[max_population=100000000]"
"$EXP" report --out results/30D_sensitivity

# Table 5.6 protocol (100D, 2e6 FEs)
"$EXP" run --dims 100 --workers "$W" --out results/100D
"$EXP" report --out results/100D

# Table 5.9 protocol (1000D, 5e6 FEs)
"$EXP" run --dims 1000 --workers "$W" --out results/1000D
"$EXP" report --out results/1000D
