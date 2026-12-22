# VOA_Discrete: Discrete Virus Optimization Algorithm (DVOA)

A Python implementation of the **discrete Virus Optimization Algorithm** of Chapter 6 of the PhD
dissertation *Virus Optimization Algorithm (VOA): A Novel Meta-heuristic for Optimization
Problems* (J. R. Cuevas, Yuan Ze University). It includes:

* the original VOA loop with five interchangeable discrete techniques (Sec. 6.2): smallest
  position value, transformation (sigmoid) function, Newton (gravity) method, swap mutation, and
  the 1-opt/2-opt moves of Fig. 6.3, plus two clearly labelled corrected variants;
* the five problem types of Sec. 6.3 (TSP, CVRP, QAP, GAP, TOP) with the standard library
  instances (`src/dvoa/data/`, sources in `SOURCES.md`);
* a seeded, parallel, resumable experiment runner, a report comparing results with Tables 6.1-6.5,
  and consistency checks of those tables.

> **Read [`docs/SPECIFICATION.md`](docs/SPECIFICATION.md) first.** Chapter 6 does not name its
> instances or give its budget, VOA settings or decoding rules, so this code is a documented
> reconstruction. The specification lists every choice made. [`results/RESULTS.md`](results/RESULTS.md)
> compares the results with the dissertation.

## Installation

Requires Python ≥ 3.9 and NumPy.

```bash
cd VOA_Discrete
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # about 100 tests, under a minute
```

## Quick start

```python
from dvoa import solve

r = solve("had12", "swap", max_fes=100_000, seed=1)   # QAPLIB had12, swap mutation
print(r.best_value, r.best_known, r.gap_percent)
print(r.best_perm)                                     # the solution, to check independently
```

Methods: `spv`, `tf`, `newton`, `swap`, `opt` (dissertation) and `opt-corrected`, `newton-mass`
(variants). Instances: `dvoa.INSTANCES` (TSPLIB, QAPLIB, Augerat A, OR-Library GAP, TOP set 1).

## Reproducing the experiments

```bash
dvoa-experiment audit                                  # checks of Tables 6.1-6.5, no runs
scripts/run_experiments.sh 13                          # every experiment in results/, 13 workers
```

or step by step:

```bash
dvoa-experiment run --out results/100k --max-fes 100000 --runs 50 --workers 13
dvoa-experiment report --out results/100k              # -> REPORT.md, summary.csv
```

* Every run has its own seed (`--seed`, default 20261222), derived from the method, instance and
  run number only, so results do not depend on the number of workers.
* Runs are appended to `runs.jsonl` as they finish; re-running a command skips finished runs.
* `metadata.json` records the package, Python and NumPy versions, the platform and the command.
* A single run can be repeated with `dvoa.experiments.execute(Task(...))`.

## Layout

```
src/dvoa/
  instances.py    readers for TSPLIB, QAPLIB, Augerat CVRP, OR-Library GAP, TOP; instance registry
  problems.py     TSP, CVRP, QAP, GAP, TOP evaluated from permutations (vectorised)
  evaluator.py    FE budget, best feasible solution, convergence trace, optimum sanity check
  operators.py    VOA replication and antivirus; permutation moves of Figs. 6.1-6.3
  encodings.py    the five techniques of Sec. 6.2 and the two variants
  voa.py          the discrete VOA loop
  reference.py    Tables 6.1-6.5 transcribed, and the inferred instance of each column
  audit.py        consistency checks of the published tables
  experiments.py  experiment runner (CLI: dvoa-experiment)
  report.py       summaries and comparison with the dissertation
  data/           benchmark instance files and SOURCES.md
tests/            unit, property and end-to-end tests
docs/             SPECIFICATION.md
scripts/          run_experiments.sh
results/          REPORT.md, summary.csv and metadata.json per experiment; RESULTS.md
```

## License

GPL-3.0-or-later, as the original VOA code. The benchmark files keep the terms of their
original libraries (see `src/dvoa/data/SOURCES.md`).
