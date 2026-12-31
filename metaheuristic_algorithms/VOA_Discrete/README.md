# VOA_Discrete: the discrete Virus Optimization Algorithm (DVOA)

This repository provides:

- **DVOA**, the discrete extension of the Virus Optimization Algorithm (VOA; Liang & Cuevas
  Juárez, 2016). It keeps VOA's strong and common viruses, replication, intensity rule and
  antivirus, works on local optima (memetic design), and adds co-infection (adaptive
  recombination between viruses) and an immune system that removes poor and redundant viruses.
  See [`docs/ALGORITHM.md`](docs/ALGORITHM.md).
- **Seven benchmark problems**, with standard library instances and published reference values
  (`src/dvoa/data/`):

  | Problem | Instances |
  |---|---|
  | Travelling salesman (TSP) | TSPLIB |
  | Capacitated vehicle routing (CVRP) | CVRPLIB set X (Uchoa et al. 2017) |
  | Quadratic assignment (QAP) | QAPLIB |
  | Generalised assignment (GAP) | OR-Library, Yagiura |
  | Team orienteering (TOP) | Chao, Golden & Wasil |
  | Permutation flow shop (PFSP) | Taillard |
  | Multidimensional knapsack (MKP) | Chu & Beasley (OR-Library) |

- **Baselines** that share the same components and budget, for a fair comparison: iterated local
  search, a memetic algorithm, simulated annealing, late-acceptance hill climbing and multi-start
  local search; and scripts that run the specialised solvers HGS-CVRP and LKH-3 as references.
- **A benchmark protocol**: separate tuning, test, ablation and held-out instances, equal tuning
  effort, 30 seeded runs, non-parametric tests. See [`docs/PROTOCOL.md`](docs/PROTOCOL.md).
- **The software design** is described in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Installation

Requires Python ≥ 3.9, NumPy, numba and SciPy; matplotlib for the figures; `elkai` (LKH-3) for
the TSP reference solver.

```bash
cd VOA_Discrete
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures,sota]"
pytest                       # 90 tests
```

The first call of each problem compiles its numba kernels, which takes a few seconds. The
compiled code is cached.

## Quick start

```python
import numpy as np
from dvoa.problems import load
from dvoa.algorithms import make

problem = load("pfsp", "ta051")                     # also: tsp, cvrp, qap, gap, top, mkp
result = make("dvoa").run(problem, 2_000, np.random.default_rng(1))
print(result.best_value, result.best_known, result.gap_percent)
print(result.best_solution)                         # re-check it: problem.objective(np.array(...))
```

The same from the command line:

```bash
dvoa-bench solve pfsp ta051 --evals 2000 --seed 1
dvoa-bench list -v                                   # the suites and their budgets
```

To use DVOA on a new problem, implement the small interface in
[`src/dvoa/problems/base.py`](src/dvoa/problems/base.py): `random_solution`, `key`,
`objective`, `local_search`, `perturb`, `crossover`, `distance` (a default is provided for
sequences) and `validate`. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Reproducing the benchmark

```bash
scripts/sota/build.sh                # optional: download and build HGS-CVRP and LKH-3
scripts/run_benchmark.sh 14          # tuning, test, ablation, held-out, solvers, reports, figures
```

or step by step:

```bash
dvoa-bench tune    --out results/tuning --workers 14                      # -> tuned.json
dvoa-bench run     --out results/main --suite test --params results/tuning/tuned.json --workers 14
dvoa-bench run     --out results/ablation --suite ablation --params results/tuning/tuned.json \
                   --algorithms dvoa,dvoa-nocoinf,dvoa-noadapt,dvoa-noimmune,dvoa-noint,dvoa-nobasin,dvoa-nodrift,dvoa-nors \
                   --workers 14
dvoa-bench run     --out results/heldout --suite heldout --params results/tuning/tuned.json --workers 14
python scripts/sota/run_sota.py --results results/main results/heldout --out results/sota --workers 14
dvoa-bench report  --out results/main                                      # REPORT.md, summary.csv
dvoa-bench figures --out results/main                                      # figures/*.pdf, *.png
```

How the results are recorded:

- Each run's seed depends only on (algorithm, instance, run), so results do not depend on the
  number of workers or the execution order.
- Finished runs are appended to `runs.jsonl`. Re-running a command continues where it stopped.
- Each row stores the best solution, the parameters, the seed and the software versions.
  `metadata.json` records every invocation.
- An error stops any run whose feasible value beats a proven optimum, because that can only be a
  bug (`docs/PROTOCOL.md`, Sec. 8).
- `runs.jsonl` files are large and are not kept in git; they are archived with each release.

## Layout

```
src/dvoa/
  problems/     TSP, CVRP, QAP, GAP, TOP, PFSP, MKP: objectives, local search (numba), moves,
                recombination, distances; load(kind, key)
  algorithms/   voa.py (DVOA), baselines.py (ILS, MA, SA, LAHC, MLS), base.py (budget, population)
  bench/        suites, tune, runner, stats, report, figures, cli (dvoa-bench)
  instances.py  file readers and the Taillard generator
  data/         instance files, bks.csv (reference values), SOURCES.md
tests/          model checks against independent code, algorithm, statistics and runner tests
docs/           ALGORITHM.md, PROTOCOL.md, ARCHITECTURE.md
scripts/        run_benchmark.sh; sota/ (build and run HGS-CVRP and LKH-3)
results/        tuning/, main/, ablation/, heldout/, sota/
```

## License

GPL-3.0-or-later, as the original VOA code. The benchmark files keep the terms of their original
libraries (see `src/dvoa/data/SOURCES.md`). HGS-CVRP and LKH-3 are not distributed with this
repository; `scripts/sota/build.sh` downloads them under their own licences.
