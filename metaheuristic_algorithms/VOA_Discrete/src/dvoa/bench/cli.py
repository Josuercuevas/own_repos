"""Command line: ``dvoa-bench {list,tune,run,report,solve}``.

Typical use (see docs/PROTOCOL.md and scripts/run_benchmark.sh)::

    dvoa-bench tune   --out results/tuning --workers 13
    dvoa-bench run    --out results/main --params results/tuning/tuned.json --workers 13
    dvoa-bench report --out results/main
    dvoa-bench solve  tsp berlin52 --evals 2000 --seed 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np

from ..algorithms import ALGORITHMS, make
from ..problems import KINDS, load
from .runner import DEFAULT_SEED, Task, load_runs, params_json, run_tasks
from .suites import HELDOUT, TUNING, ablation_instances, budget, size, suite_instances, test_instances
from .tune import tune, tuned_params

MAIN_ALGORITHMS = "dvoa,ils,ma,sa,lahc,mls"
ABLATION_ALGORITHMS = "dvoa,dvoa-nocoinf,dvoa-noadapt,dvoa-noimmune,dvoa-noint,dvoa-nobasin,dvoa-nodrift,dvoa-nors"


def _split(v: str) -> List[str]:
    return [x for x in v.split(",") if x]


def cmd_list(a):
    for kind in _split(a.kinds):
        test = test_instances(kind)
        print(f"{kind}: {len(test)} test instances ({len(ablation_instances(kind))} in the ablation "
              f"suite), {len(TUNING[kind])} tuning instances, {len(HELDOUT[kind])} held-out instances")
        for inst in test if a.verbose else []:
            print(f"   {inst:12s} size {size(kind, inst):5d}  evals {budget(kind, inst)}")


def cmd_tune(a):
    chosen = tune(_split(a.kinds), Path(a.out), a.workers, a.runs)
    for alg, by_kind in chosen.items():
        for kind, v in by_kind.items():
            print(f"{alg:5s} {kind:5s} {v['params']}  (average rank {v['avg_rank']:.2f})")


def build_tasks(a) -> List[Task]:
    algs = _split(a.algorithms)
    for alg in algs:
        if alg not in ALGORITHMS:
            raise SystemExit(f"unknown algorithm {alg!r}; choose from {ALGORITHMS}")
    params_file = Path(a.params) if a.params else None
    if params_file is not None and not params_file.exists():
        raise SystemExit(f"{params_file} not found (run `dvoa-bench tune` first)")
    tasks = []
    for kind in _split(a.kinds):
        insts = ([i for i in _split(a.instances) if _exists(kind, i)] if a.instances
                 else suite_instances(kind, a.suite))
        for inst in insts:
            n_evals = a.evals or budget(kind, inst)
            for alg in algs:
                p = params_json(tuned_params(params_file, alg, kind) if params_file else {})
                tasks += [Task(alg, kind, inst, r, n_evals, p, a.seed) for r in range(a.runs)]
    return tasks


def _exists(kind, inst) -> bool:
    try:
        load(kind, inst)
        return True
    except (KeyError, FileNotFoundError):
        return False


def cmd_run(a):
    tasks = build_tasks(a)
    run_tasks(tasks, Path(a.out), a.workers, {"stage": "run", "suite": a.suite, "params_file": a.params,
                                               "algorithms": a.algorithms, "kinds": a.kinds})


def cmd_report(a):
    from .report import write_report
    out = Path(a.out)
    rows = load_runs(out / "runs.jsonl")
    if not rows:
        raise SystemExit(f"no runs in {out / 'runs.jsonl'}")
    seeds = {r["task"]["base_seed"] for r in rows}
    if len(seeds) > 1:
        raise SystemExit(f"runs with different base seeds {sorted(seeds)} in one folder")
    budgets = {}
    for r in rows:
        t = r["task"]
        budgets.setdefault((t["kind"], t["instance"]), set()).add(t["max_evals"])
    mixed = sorted(k for k, b in budgets.items() if len(b) > 1)
    if mixed:
        raise SystemExit(f"runs with different budgets on the same instance in one folder: {mixed[:5]}")
    print(f"wrote {write_report(rows, out)}")


def cmd_figures(a):
    from .figures import make_all
    for path in make_all(Path(a.out), Path(a.to) if a.to else None):
        print(f"wrote {path}")


def cmd_solve(a):
    problem = load(a.kind, a.instance)
    params = json.loads(a.params) if a.params else {}
    res = make(a.algorithm, params).run(problem, a.evals or budget(a.kind, a.instance),
                                        np.random.default_rng(a.seed))
    print(json.dumps({k: v for k, v in res.to_dict().items() if k not in ("trace", "best_solution")}, indent=2))
    if a.show_solution:
        print(res.best_solution)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="dvoa-bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="instances and budgets of the benchmark")
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("tune", help="tune DVOA, ILS and MA on the tuning instances")
    p.add_argument("--out", default="results/tuning")
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("run", help="run the comparison on the test instances")
    p.add_argument("--out", default="results/main")
    p.add_argument("--algorithms", default=MAIN_ALGORITHMS)
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--instances", default="", help="comma-separated subset (default: the --suite)")
    p.add_argument("--suite", default="test", choices=["test", "ablation", "heldout", "tuning"])
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--evals", type=int, default=0, help="override the budget rule")
    p.add_argument("--params", default="", help="tuned.json from `dvoa-bench tune`")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="summary.csv and REPORT.md from runs.jsonl")
    p.add_argument("--out", default="results/main")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("figures", help="figures (PDF and PNG) from runs.jsonl; needs matplotlib")
    p.add_argument("--out", default="results/main", help="results folder")
    p.add_argument("--to", default="", help="output folder (default: <out>/figures)")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("solve", help="one run of one algorithm on one instance")
    p.add_argument("kind", choices=KINDS)
    p.add_argument("instance")
    p.add_argument("--algorithm", default="dvoa")
    p.add_argument("--params", default="", help='JSON, e.g. \'{"n_strong": 4}\'')
    p.add_argument("--evals", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--show-solution", action="store_true")
    p.set_defaults(func=cmd_solve)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main(sys.argv[1:])
