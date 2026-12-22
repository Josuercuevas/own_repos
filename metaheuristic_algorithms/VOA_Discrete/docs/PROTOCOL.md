# Benchmark protocol

This document fixes how DVOA is evaluated **before** the reported experiments are run. The
selection rules, budgets, tuning procedure and statistical tests below are implemented in
`dvoa.bench` and applied mechanically. Changes after the reported experiments have started must
be listed in the "Changes" section at the end, with the date and reason.

## 1. Question

Is the discrete VOA (DVOA, `docs/ALGORITHM.md`) a competitive search strategy for permutation and
assignment problems when it uses the same problem-specific components (local search, moves) as
standard alternatives?

To isolate the search strategy, all algorithms share:

- one implementation of each problem (objective, local search, kick moves, crossover);
- the same budget, counted in local-search calls (Sec. 4).

## 2. Algorithms

| Name | Description | Tuned |
|---|---|---|
| `dvoa` | Discrete VOA with local search (`dvoa.algorithms.voa`) | yes |
| `ils` | Iterated local search (Lourenço, Martin & Stützle 2003) | yes |
| `ma` | Steady-state memetic algorithm (Moscato 1989; Merz & Freisleben 2000; Prins 2004) | yes |
| `mls` | Multi-start local search | no parameters |
| `dvoa-noint` | Ablation: DVOA without the intensity mechanism | DVOA's parameters |
| `dvoa-noav` | Ablation: DVOA without the antivirus | DVOA's parameters |
| `dvoa-nors` | Ablation: DVOA without the stagnation restart | DVOA's parameters |

`mls` is the reference point. A population method that does not beat restarting the local
search from random solutions contributes nothing.

## 3. Problems and instances

All instance files are vendored in `src/dvoa/data/`. Their origin and the reference values are
documented in `data/SOURCES.md` and `data/bks.csv`.

| Problem | Library | Sense | Objective conventions |
|---|---|---|---|
| TSP | TSPLIB (Reinelt 1991) | min | TSPLIB distances (nint EUC_2D, ATT) |
| CVRP | Augerat sets A, B, P (CVRPLIB) | min | rounded Euclidean distances; fleet size free |
| QAP | QAPLIB (Burkard, Karisch & Rendl 1997), n ≤ 100 | min | Koopmans–Beckmann |
| GAP | OR-Library gap1–12 (max), gapa–d and Yagiura C/D/E (min) | as published | capacity is a hard constraint |
| TOP | Chao, Golden & Wasil (1996) sets 4–7 | max | real Euclidean distances, length ≤ tmax |

**Tuning instances** (used only for parameter tuning and for algorithm design; never reported in
the comparison) are listed in `dvoa.bench.suites.TUNING`.

**Test instances**: every vendored instance that is not a tuning instance and satisfies all of the
following rules (`dvoa.bench.suites.test_instances`):

- it has a published reference value;
- TSP: 100 ≤ n ≤ 1002 cities;
- QAP: 20 ≤ n ≤ 100;
- GAP: at most 400 jobs;
- TOP: sets 4–7 only. Sets 1–3 have at most 33 customers and are solved by every method.

Run `dvoa-bench list -v` to see the resulting list.

## 4. Budget

One evaluation is one local-search call on a new candidate solution. Each run gets
`max(2000, FACTOR × size)` evaluations, where size is the number of cities, customers,
facilities or jobs:

| Problem | TSP | CVRP | QAP | GAP | TOP |
|---|---|---|---|---|---|
| FACTOR | 20 | 100 | 100 | 50 | 100 |

Wall-clock time is recorded and reported. It is not the budget, because it depends on the
machine.

## 5. Tuning (equal effort)

- DVOA, ILS and MA each have a grid of 12 configurations (`dvoa.bench.tune.GRIDS`).
- Every configuration is run 5 times on every tuning instance of a problem, with seeds disjoint
  from those of the comparison.
- For each tuning instance, the configurations of one algorithm are ranked by mean result. The
  configuration with the lowest average rank is selected, per problem; ties go to the first in
  grid order.
- The selected parameters and all scores are written to `results/tuning/tuned.json`.

## 6. Runs and statistics

- 30 independent runs per algorithm and instance.
- Base seed 20261222. Each run's seed is derived from (algorithm, instance, run number), so
  runs are independent of execution order and worker count.
- **Per instance:** two-sided Mann–Whitney U test between `dvoa` and each other algorithm on the
  30 final values, Holm-corrected over the comparisons on that instance, at α = 0.05. The effect
  size is the Vargha–Delaney A12. The reports list win/tie/loss counts.
- **Per problem:** Friedman test on the per-instance mean values, with average ranks. Wilcoxon
  signed-rank tests of `dvoa` against each other algorithm over the instances, Holm-corrected.
- Reported for each instance: mean and best gap to the reference value, number of runs reaching
  it, feasible runs, and mean time.
- Infeasible final solutions are counted as the worst possible result.

## 7. Integrity checks built into the code

- A feasible value better than a proven optimum stops the run with an error, because it can only
  come from a bug. This applies wherever the conventions are identical: TSP, QAP and GAP
  instances with proven optima. CVRP and TOP reference values were obtained under slightly
  different conventions, so the check is not applied to them.
- Every result row stores:
  - the best solution, so any reported value can be re-evaluated;
  - the parameters, seed and software versions.
- The test suite checks the objectives and local searches against independent implementations.
  It also checks that QAPLIB's published solutions reproduce their published values.

## 8. Reproducing

```bash
pip install -e ".[dev]"
pytest                                  # all tests
scripts/run_benchmark.sh 13             # tuning, main comparison, report (13 workers)
```

Results are written to `results/tuning/` and `results/main/`. `REPORT.md` and `summary.csv` are
regenerated from `runs.jsonl` with `dvoa-bench report`.

## Changes

(none yet)
