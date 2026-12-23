# VOA_Discrete: the discrete Virus Optimization Algorithm (DVOA)

This repository provides:

- **DVOA**, the discrete extension of the Virus Optimization Algorithm (VOA; Liang & Cuevas Juárez,
  2016), as a memetic algorithm. It keeps
  VOA's strong and common viruses, intensity rule, antivirus and population control, and works
  on permutation and assignment problems with local search. See
  [`docs/ALGORITHM.md`](docs/ALGORITHM.md).
- **Five benchmark problems**, with standard library instances and published reference values
  (`src/dvoa/data/`):

  | Problem | Instances |
  |---|---|
  | TSP | TSPLIB |
  | CVRP | CVRPLIB set X (Uchoa et al. 2017) |
  | QAP | QAPLIB |
  | GAP | OR-Library, Yagiura |
  | TOP | Chao |

- **Baselines** that share the same components and budget, for a fair comparison: iterated local
  search, a memetic algorithm, and multi-start local search.
- **A benchmark protocol** fixed before the experiments: separate tuning and test instances,
  equal tuning effort, 30 seeded runs, and non-parametric tests. See
  [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Installation

Requires Python ≥ 3.9, NumPy, numba and SciPy.

```bash
cd VOA_Discrete
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                       # 56 tests
```

The first call of each problem compiles its numba kernels, which takes a few seconds. The
compiled code is cached.

## Quick start

```python
import numpy as np
from dvoa.problems import load
from dvoa.algorithms import make

problem = load("tsp", "pr1002")                     # also: cvrp, qap, gap, top
result = make("dvoa").run(problem, 20_000, np.random.default_rng(1))
print(result.best_value, result.best_known, result.gap_percent)
print(result.best_solution)                         # re-check it: problem.objective(np.array(...))
```

The same from the command line:

```bash
dvoa-bench solve tsp pr1002 --evals 20000 --seed 1
dvoa-bench list -v                                   # the test instances and their budgets
```

To use DVOA on a new problem, implement the small interface in
[`src/dvoa/problems/base.py`](src/dvoa/problems/base.py):

- `random_solution`
- `key`
- `objective`
- `local_search`
- `perturb`
- `crossover` (needed only by the MA baseline)
- `validate`

## Reproducing the benchmark

```bash
scripts/run_benchmark.sh 13          # tuning -> comparison -> report, 13 worker processes
```

or step by step:

```bash
dvoa-bench tune   --out results/tuning --workers 13        # -> results/tuning/tuned.json
dvoa-bench run    --out results/main --params results/tuning/tuned.json --workers 13
dvoa-bench report --out results/main                       # -> REPORT.md, summary.csv
```

How the results are recorded:

- Each run's seed depends only on (algorithm, instance, run), so results do not depend on the
  number of workers or the execution order.
- Finished runs are appended to `runs.jsonl`. Re-running a command continues where it stopped.
- Each row stores the best solution, the parameters, the seed and the software versions.
  `metadata.json` records every invocation.
- An error stops any run whose feasible value beats a proven optimum, because that can only be a
  bug (`docs/PROTOCOL.md` Sec. 7).

## Layout

```
src/dvoa/
  problems/     TSP, CVRP, QAP, GAP, TOP: objectives, local search (numba), moves; load(kind, key)
  algorithms/   voa.py (DVOA), baselines.py (ILS, MA, MLS), base.py (budget, results)
  bench/        suites (instances, budgets), tune, runner, stats, report, cli (dvoa-bench)
  instances.py  file readers
  data/         instance files, bks.csv (reference values), SOURCES.md
tests/          model checks against independent code, algorithm, statistics and runner tests
docs/           ALGORITHM.md (the algorithm), PROTOCOL.md (benchmark protocol)
scripts/        run_benchmark.sh, design_study.py
results/        design_study.txt, tuning/, main/
```

## License

GPL-3.0-or-later, as the original VOA code. The benchmark files keep the terms of their original
libraries (see `src/dvoa/data/SOURCES.md`).
