# Software architecture

This page explains how the `dvoa` package is organised, how one run flows through it, and how a
benchmark experiment is produced. The algorithm itself is described in
[`ALGORITHM.md`](ALGORITHM.md) and the experimental protocol in [`PROTOCOL.md`](PROTOCOL.md).

## 1. Layers

The package has three layers. Each layer depends only on the one below it.

```mermaid
flowchart TB
  subgraph bench["dvoa.bench: experiments (dvoa-bench CLI)"]
    suites["suites<br/>tuning / test / ablation / held-out, budget rule"]
    tune["tune<br/>equal-size grids, rank-based selection"]
    runner["runner<br/>seeded tasks, process pool, resumable JSONL"]
    stats["stats<br/>Mann-Whitney + Holm, A12, Friedman, Wilcoxon"]
    report["report<br/>REPORT.md, summary.csv"]
    figures["figures<br/>convergence, ranks, ablation, dynamics"]
  end
  subgraph algs["dvoa.algorithms: search strategies"]
    dvoa["DVOA (voa.py)"]
    base_alg["ILS, MA, SA, LAHC, MLS (baselines.py)"]
    budget["Budget, Population, RunResult (base.py)"]
  end
  subgraph probs["dvoa.problems: problem models"]
    iface["Problem interface (base.py)"]
    tsp["TSP"]
    cvrp["CVRP"]
    qap["QAP"]
    gap["GAP"]
    top["TOP"]
    pfsp["PFSP"]
    mkp["MKP"]
  end
  data[("data/<br/>instances, bks.csv, SOURCES.md")]
  bench --> algs --> probs
  probs --> data
  suites --> data
```

| Layer | Modules | Responsibility |
|---|---|---|
| Problems | `problems/{tsp,cvrp,qap,gap,top,pfsp,mkp}.py`, `instances.py` | Read or generate an instance, represent a solution as an integer array, evaluate it, and provide the local search, kick moves, recombination and solution distance. The hot loops are numba-compiled. |
| Algorithms | `algorithms/voa.py`, `algorithms/baselines.py`, `algorithms/base.py` | Search strategies. They see a problem only through the `Problem` interface and spend evaluations only through `Budget`. |
| Experiments | `bench/*.py` | Choose instances and budgets, tune, run seeded tasks in parallel, store every run, and compute the statistics, report and figures. |

## 2. The problem interface

Every algorithm uses exactly the same methods of a problem, so the algorithms differ only in how
they use them:

| Method | Meaning |
|---|---|
| `random_solution(rng)` | a random solution (permutation, assignment or 0/1 vector) |
| `key(sol)` | the value all algorithms minimise; infeasible solutions get a key larger than every feasible one |
| `objective(sol)` | `(value, feasible)` in the problem's own sense (min or max); this is what is reported |
| `local_search(sol)` | a deterministic local search; returns `(local optimum, key)` |
| `perturb(sol, k, rng)` | `k` random kick moves (the replication operator of DVOA and the kick of ILS) |
| `crossover(a, b, rng)` | problem-specific recombination (DVOA's co-infection, MA) |
| `distance(a, b)` | dissimilarity in [0, 1] (broken pairs for sequences, Hamming for vectors; DVOA's immune system, MA's diversity survival) |
| `validate(sol)` | an independent feasibility check used by the tests |

Problems never draw random numbers themselves: every random choice uses the generator passed in,
so a run is fully determined by its seed.

## 3. One run

```mermaid
sequenceDiagram
  participant R as runner.execute(task)
  participant A as algorithm (DVOA / ILS / MA / SA / LAHC / MLS)
  participant B as Budget
  participant P as Problem
  R->>P: load(kind, instance)
  R->>A: make(name, params).run(P, max_evals, rng(seed of task))
  loop until the budget is spent
    A->>P: random_solution / perturb / crossover
    A->>B: submit(solution)
    B->>P: local_search(solution)
    P-->>B: local optimum, key
    B->>B: evals += 1; record improvements of the best; check against proven optima
    B-->>A: local optimum, key
  end
  A-->>R: RunResult (best value and solution, gap, evals, seconds, trace, info)
  R->>R: append one JSON line to runs.jsonl
```

* **One evaluation is one local-search call on a new solution.** `Budget.submit` is the only
  way to evaluate a solution, so every algorithm is charged in the same unit.
* **Integrity guard.** If a feasible value is better than a *proven optimum* computed under the
  same conventions, `Budget` raises an error. That can only be a bug in an objective or a local
  search.
* **Seeds.** The seed of a run is derived from `(algorithm, instance, run, base seed)`, so a
  result does not depend on the number of workers or on the order of execution.

## 4. An experiment

```mermaid
flowchart LR
  lib["instance libraries<br/>+ bks.csv"] --> split["fixed split<br/>tuning / test / ablation / held-out"]
  split --> tune["dvoa-bench tune"] --> tuned[("tuned.json")]
  tuned --> run["dvoa-bench run<br/>(test, ablation, held-out)"] --> runs[("runs.jsonl<br/>metadata.json")]
  runs --> rep["dvoa-bench report"] --> out1[("REPORT.md<br/>summary.csv")]
  runs --> fig["dvoa-bench figures"] --> out2[("figures/*.pdf, *.png")]
  runs --> sota["scripts/sota/run_sota.py<br/>HGS-CVRP, LKH-3"] --> out3[("results/sota")]
```

Every stage reads only the files of the stage before it, so each artefact can be checked or
recomputed on its own:

* `runs.jsonl` holds one line per run: the task (algorithm, instance, run, budget, parameters,
  base seed), the best value and solution, the convergence trace, and algorithm-specific
  information (for DVOA: iterations, restarts, co-infections, immune culls and the population
  dynamics, including the co-infection probability).
* `metadata.json` records every invocation with the software versions and the machine.
* Commands are resumable: a run that is already in `runs.jsonl` is not executed again.

## 5. Extending the package

* **A new problem:** implement the interface of section 2 in `problems/`, register it in
  `problems/__init__.py`, add its instances and reference values to `data/`, and add a model
  test that checks the objective and the local search against independent code.
* **A new algorithm:** implement `run(problem, max_evals, rng) -> RunResult` using `Budget` for
  every evaluation, and register it in `algorithms/__init__.py` (`make`).
