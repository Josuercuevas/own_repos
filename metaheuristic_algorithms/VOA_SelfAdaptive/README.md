# VOA_SelfAdaptive — Self-adaptive Virus Optimization Algorithm (SaVOA)

A Python implementation of the **Self-adaptive Virus Optimization Algorithm (SaVOA)**
(J. R. Cuevas, PhD dissertation, Chapter 5), together with the **original VOA**
(Liang & Cuevas, *Engineering Optimization* 48(1), 2016). It includes the 16-function
benchmark suite and an experiment harness that re-runs the dissertation's protocol
(Tables 5.3, 5.6 and 5.9) and compares the results with the published numbers.

> **Read [`docs/SPECIFICATION.md`](docs/SPECIFICATION.md) before using the results.** It maps each
> equation to the code and documents every place where the published description is ambiguous,
> together with the choice made. [`results/RESULTS.md`](results/RESULTS.md) has the replication
> results and how they compare with the dissertation.

## Installation

Requires Python ≥ 3.9.

```bash
cd VOA_SelfAdaptive
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
pytest                      # ~200 tests, a few seconds
```

## Quick start

```python
import numpy as np
from savoa import SaVOA, SaVOAConfig, Problem, get_benchmark

problem = Problem(get_benchmark("rastrigin"), dim=30, max_fes=1_000_000)
result = SaVOA(SaVOAConfig()).run(problem, np.random.default_rng(42))
print(result.best_error, result.fes)          # |F(x) - F(x*)|, evaluations used
```

Or as a one-liner: `savoa.optimize("rastrigin", dim=30, max_fes=10**6, seed=42)`.

To optimise your own function, wrap it in a `savoa.Benchmark` (vectorised: `(m, n) -> (m,)`,
with bounds and the known optimum if any) and pass it to `Problem`.

### Algorithms

| Name in the harness | Class / config | What it is |
|---|---|---|
| `savoa` | `SaVOA(SaVOAConfig())` | SaVOA with the standard log-normal δ self-adaptation (default) |
| `savoa-literal` | `SaVOA(SaVOAConfig(delta_update="literal"))` | SaVOA with Eq. (5-6)/(5-7) exactly as printed |
| `voa` | `VOA(VOAConfig(...))` | original VOA with the DoE settings of Tables 5.2/5.5/5.10 |

## Reproducing the dissertation experiments

```bash
# 30D, 16 functions x 3 algorithms x 30 runs, 1e6 FEs each (a few minutes on 14 cores)
savoa-experiment run --dims 30 --workers 14 --out results/table5_3
savoa-experiment report --out results/table5_3            # -> REPORT.md, summary.csv

# 100D (2e6 FEs) and 1000D (5e6 FEs): Tables 5.6 and 5.9
savoa-experiment run --dims 100 --out results/table5_6
savoa-experiment run --dims 1000 --out results/table5_9

# Origin-bias check: the same functions with the optimum moved to a random point
savoa-experiment run --dims 30 --shifted --algorithms savoa,voa --out results/table5_3
```

* Runs are written to `runs.jsonl` as they finish. Re-running the same command skips runs that
  are already there, so an interrupted experiment can be resumed.
* Every run has its own deterministic seed (`--seed`, default 20261221). A single run can be
  reproduced bit-for-bit on the same platform with `savoa.experiments.execute(Task(...))`.
* `metadata.json` records the package, Python and NumPy versions, the platform and the exact
  command.
* `--max-fes` and `--runs` override the dissertation protocol, e.g. for quick checks.

## Project layout

```
src/savoa/
  benchmarks.py   16 benchmark functions (vectorised), domains, optima, location shifts
  problem.py      budgeted objective: counts FEs, enforces the budget, tracks the best point
  operators.py    shared operators: antivirus (Eq. 3-1), bound repair, multiplicative replication
  voa.py          original VOA (Chapter 3)
  savoa.py        SaVOA (Chapter 5, Fig. 5.2, Eq. 5-1 .. 5-7)
  reference.py    numbers transcribed from Tables 5.2-5.10 of the dissertation
  experiments.py  parallel, resumable, seeded experiment runner (CLI: savoa-experiment)
  report.py       summary statistics, Welch tests vs. the dissertation, REPORT.md
tests/            unit, property and end-to-end tests
docs/             SPECIFICATION.md
results/          experiment outputs and RESULTS.md
```

## License

GPL-3.0-or-later, as the original VOA code.
