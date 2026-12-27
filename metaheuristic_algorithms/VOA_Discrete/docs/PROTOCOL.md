# Benchmark protocol

This document fixes how DVOA is evaluated. The selection rules, budgets, tuning procedure and
statistical tests below are implemented in `dvoa.bench` and applied mechanically. Changes made
after an experiment has started are listed in the "Changes" section at the end, with the date
and the reason.

## 1. Question

Is the discrete VOA (DVOA, `docs/ALGORITHM.md`) a competitive search strategy for permutation and
assignment problems when it uses the same problem-specific components (local search, moves) as
standard alternatives?

To isolate the search strategy, all algorithms share:

- one implementation of each problem (objective, local search, kick moves, crossover);
- the same budget, counted in local-search calls (Sec. 4).

## 2. Stages

The work has two stages, kept in separate result folders.

1. **Development** (`results/development/`). The first version of DVOA was tuned and run on the
   full test suite. It ranked behind ILS on all five problems. Its runs were then used to find
   out why, and the design was changed using the **tuning instances only** (`docs/ALGORITHM.md`,
   Sec. 4). The development results are kept and reported as such.
2. **Final evaluation** (`results/tuning/`, `results/main/`, `results/heldout/`). The design was
   frozen on 2026-12-23, before any run of the final version on a test instance. It was then:
   - re-tuned with the procedure of Sec. 5;
   - run on the test suite, together with the first version and the ablation variants
     (`results/main/`);
   - run once on a **held-out suite** of larger instances that no version of DVOA was ever run
     on during development (`results/heldout/`).

   The held-out suite tests whether the design changes were fitted to the test instances seen
   in the development stage.

## 3. Algorithms

| Name | Description | Parameters |
|---|---|---|
| `dvoa` | DVOA, final version (`dvoa.algorithms.voa`) | tuned |
| `ils` | Iterated local search (Lourenço, Martin & Stützle 2003) | tuned |
| `ma` | Steady-state memetic algorithm (Moscato 1989; Merz & Freisleben 2000; Prins 2004) | tuned |
| `mls` | Multi-start local search | none |
| `dvoa-v1` | First version of DVOA (no basin floor, ties keep the older virus) | DVOA's |
| `dvoa-nobasin` | Final DVOA without the basin floor | DVOA's |
| `dvoa-nodrift` | Final DVOA without plateau drift (ties keep the older virus) | DVOA's |
| `dvoa-noint` | Final DVOA without the intensity rule | DVOA's |
| `dvoa-noav` | Final DVOA without the antivirus | DVOA's |
| `dvoa-nors` | Final DVOA without the stagnation restart | DVOA's |

`mls` is the reference point. A population method that does not beat restarting the local
search from random solutions contributes nothing. The variants use DVOA's tuned parameters, so
each one differs from `dvoa` in a single component (`dvoa-v1` in two).

## 4. Problems, instances and budget

All instance files are vendored in `src/dvoa/data/`. Their origin and the reference values are
documented in `data/SOURCES.md` and `data/bks.csv`.

| Problem | Library | Sense | Objective conventions |
|---|---|---|---|
| TSP | TSPLIB (Reinelt 1991) | min | TSPLIB distances (nint EUC_2D, ATT) |
| CVRP | Uchoa et al. (2017) set X (CVRPLIB) | min | rounded Euclidean distances; number of routes free (the set-X convention) |
| QAP | QAPLIB (Burkard, Karisch & Rendl 1997) | min | Koopmans–Beckmann |
| GAP | OR-Library gap1–12 (max), gapa–d and Yagiura C/D/E (min) | as published | capacity is a hard constraint |
| TOP | Chao, Golden & Wasil (1996) sets 4–7 | max | real Euclidean distances, length ≤ tmax |

**Tuning instances** (`dvoa.bench.suites.TUNING`, 18 instances) are used only for parameter
tuning and for algorithm design. They are never part of a reported comparison.

**Test instances** (`dvoa.bench.suites.test_instances`, 426 instances): every vendored instance
that is not a tuning or held-out instance and satisfies all of the following rules:

- it has a published reference value obtained under the model's conventions;
- TSP: 100 ≤ n ≤ 1002 cities;
- CVRP: set X with n ≤ 400 customers. The Augerat sets A, B and P are shipped for the unit
  tests, but their CVRPLIB optima assume a fixed number of vehicles, so they are not test
  instances;
- QAP: 20 ≤ n ≤ 100;
- GAP: at most 400 jobs;
- TOP: sets 4–7 only. Sets 1–3 have at most 33 customers and are solved by every method.

**Held-out instances** (`dvoa.bench.suites.HELDOUT`, 21 instances), chosen by size alone,
immediately above the test limits:

- TSP: the nine TSPLIB instances with 1002 < n ≤ 1432 and a proven optimum;
- CVRP: the nine smallest set-X instances above the test limit (410 ≤ n ≤ 490);
- QAP: the three QAPLIB instances with 100 < n ≤ 150 (esc128, tai150b, tho150).

GAP and TOP have no held-out instances. The next GAP instances (n = 900) cost about 20 times a
test run, and every TOP instance of sets 4–7 with a reference value is already a test instance.
Held-out runs use the parameters tuned for the problem and only `dvoa`, `ils`, `ma` and `mls`.

Run `dvoa-bench list -v` to see the test suite.

**Budget.** One evaluation is one local-search call on a new candidate solution. Each run gets
`max(2000, FACTOR × size)` evaluations, where size is the number of cities, customers,
facilities or jobs:

| Problem | TSP | CVRP | QAP | GAP | TOP |
|---|---|---|---|---|---|
| FACTOR | 20 | 100 | 100 | 50 | 100 |

Wall-clock time is recorded and reported. It is not the budget, because it depends on the
machine.

## 5. Tuning (equal effort)

- DVOA, ILS and MA each have a grid of 12 configurations (`dvoa.bench.tune.GRIDS`):
  - ILS: kick ∈ {1, 2, 3, 4, 8, 16} × restart after {never, 500} evaluations without improvement;
  - DVOA: strong change ∈ {1, 2, 3, 4, 8, 16} kick moves (common change twice as large) ×
    antivirus {VOA's, below-average viruses only};
  - MA: population ∈ {10, 20, 40} × mutation probability {0.2, 0.5} × kick {2, 8}.
- Every configuration is run 5 times on every tuning instance of a problem, with seeds disjoint
  from those of the comparison (base seed 20261223).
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
- **Per problem:** Friedman test on the per-instance mean gaps to the reference value, with
  average ranks. Wilcoxon signed-rank tests of `dvoa` against each other algorithm over the
  instances, Holm-corrected. Gaps, unlike raw values, are on the same scale for every instance.
  The figures add the Nemenyi critical difference to the average ranks.
- Reported for each instance: mean and best gap to the reference value, number of runs reaching
  it, feasible runs, and mean time.
- Infeasible final solutions are counted as the worst possible result: they rank last in every
  test, and no instance is excluded because of them.

## 7. Integrity checks built into the code

- A feasible value better than a proven optimum stops the run with an error, because it can only
  come from a bug. It applies to TSP, CVRP (set X) and GAP instances with proven optima. QAP
  reference values are recorded with status "unknown" (`data/SOURCES.md`); the test suite
  re-evaluates QAPLIB's published solutions instead. TOP reference values use different distance
  conventions, so the check is not applied to them.
- The test suite re-evaluates all 100 published CVRPLIB set-X solutions with the CVRP model.
  Each one is feasible and reproduces its published cost exactly.
- The test suite re-evaluates every QAPLIB `.sln` permutation and checks that it reaches the
  reference value. The one exception, the tuning instance tai40a, is documented in the test.
- Every result row stores:
  - the best solution, so any reported value can be re-evaluated;
  - the parameters, seed and software versions.
- The test suite checks the objectives and local searches against independent implementations.

## 8. Reproducing

```bash
pip install -e ".[dev,figures]"
pytest                                  # all tests
scripts/run_benchmark.sh 14             # tuning, test suite, held-out suite, reports, figures
```

Results are written to `results/tuning/`, `results/main/` and `results/heldout/`. `REPORT.md`,
`summary.csv` and the figures are regenerated from `runs.jsonl` with `dvoa-bench report` and
`dvoa-bench figures`.

## Changes

- **2026-12-22, during the development run, before any of its results were inspected.** An
  independent code review found problems in the report generation only. No algorithm, problem
  model or run was changed. The fixes:
  - Per-problem tests use mean gaps instead of mean values, so that large-valued instances do
    not dominate the Wilcoxon test.
  - Instances where an algorithm had an infeasible run are kept and counted as its worst
    result. Before, they were silently dropped from the per-problem tests.
  - The section without local search compared against the wrong reference algorithm and
    crashed.
  - `dvoa-bench report` refuses folders that mix budgets.
- **2026-12-22, CVRP instance set replaced, before any CVRP result of the development run was
  inspected.** The code review found that the CVRP model, whose number of routes is free, was
  compared with Augerat optima computed for a fixed number of vehicles. Short runs went below
  some proven optima, for example 945 against 989 on P-n55-k15.
  - CVRP now uses the set of Uchoa et al. (2017), whose CVRPLIB reference values use the
    model's conventions. All 100 published solutions were checked to reproduce their values.
  - The size limit n ≤ 400 was set from timing runs only. Seven X instances were run for 150 to
    200 evaluations to measure the time per local-search call. It keeps the CVRP compute at
    about 55 CPU hours instead of 425 for the whole set.
  - The tuning instances are the set-X instances at the 1st, 2nd and 3rd size quartiles of
    those with n ≤ 400: X-n167-k10, X-n237-k14 and X-n308-k13.
  - CVRP was re-tuned with the unchanged procedure of Sec. 5, and its comparison was rerun.
    The Augerat CVRP rows of both stages were discarded unread.
- **2026-12-22, runner fix, no effect on results.** The first attempts at the development run
  produced no results. Submitting about 90,000 tasks at once deadlocked Python 3.9's
  `ProcessPoolExecutor` (CPython gh-105829). The runner now keeps at most four tasks per worker
  in flight. Each run's seed depends only on its task, so results do not depend on submission
  order.
- **2026-12-23, end of the development stage (Sec. 2).** The development run finished. DVOA
  beat multi-start local search on 302 of 426 instances but ranked behind ILS on all five
  problems. The following changes were made before any run of the final version on a test or
  held-out instance:
  - The design was revised using the tuning instances only. Three screening rounds of 10 runs
    per instance compared design variants with the tuned ILS and MA. Their seed (20261224)
    differs from those of tuning and testing. The diagnosis and the variants are described in
    `docs/ALGORITHM.md`, Sec. 4.
  - The DVOA tuning grid was changed. The old grid allowed strong changes of at most 4 moves,
    while the ILS grid allowed kicks of up to 16, and ILS chose 16 on QAP and TOP. The new DVOA
    grid uses the same six kick strengths as ILS (Sec. 5).
  - ILS and MA were not re-tuned: their grids, tuning instances, seeds and code are unchanged.
    Their tuning rows were copied from the development stage after a sample of 12 of them was
    re-run and reproduced exactly.
  - The held-out suite was added (Sec. 4).
  - The development results moved to `results/development/`.
