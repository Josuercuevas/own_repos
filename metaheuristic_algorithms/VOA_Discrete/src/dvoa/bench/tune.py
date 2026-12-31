"""Parameter tuning with equal effort for every algorithm.

For each problem kind and each tunable algorithm, every configuration of a grid of the same size
(12 configurations) is run ``runs`` times on the kind's *tuning* instances, which are never used
in the reported comparison (``suites.TUNING``). On each tuning instance the configurations of one
algorithm are ranked by their mean key (lower is better, ties share the rank); the configuration
with the lowest average rank is selected (ties: the first in grid order). The selected parameters
and all scores are written to ``tuned.json``.
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import rankdata

from .runner import DEFAULT_SEED, Task, params_json, run_tasks
from .suites import TUNING, budget


def _grid(**axes) -> List[Dict]:
    keys = list(axes)
    return [dict(zip(keys, values)) for values in itertools.product(*axes.values())]


GRIDS: Dict[str, List[Dict]] = {
    # 12 configurations per algorithm; the six kick strengths are shared by every kick-based
    # method (DVOA's common change is twice its strong change)
    "dvoa": [{"kick_strong": k, "kick_common": 2 * k, "patience": pt}
             for k in (1, 2, 3, 4, 8, 16) for pt in (8, 20)],
    "ils": _grid(kick=[1, 2, 3, 4, 8, 16], restart_after=[0, 500]),
    "ma": _grid(population=[10, 20, 40], kick=[2, 8], survival=["replace_worst", "immune"]),
    "sa": _grid(kick=[1, 2, 3, 4, 8, 16], t0=[0.001, 0.01]),
    "lahc": _grid(kick=[1, 2, 3, 4, 8, 16], history=[10, 100]),
}
assert len({len(g) for g in GRIDS.values()}) == 1, "equal tuning effort: grids must have equal size"

TUNING_RUNS = 5
TUNING_SEED = DEFAULT_SEED + 1  # tuning runs never share random streams with the reported runs


def tuning_tasks(kinds, runs: int = TUNING_RUNS) -> List[Task]:
    tasks = []
    for kind in kinds:
        for inst in TUNING[kind]:
            n_evals = budget(kind, inst)
            for alg, grid in GRIDS.items():
                for params in grid:
                    for r in range(runs):
                        tasks.append(Task(alg, kind, inst, r, n_evals, params_json(params), TUNING_SEED))
    return tasks


def select(rows: List[Dict]) -> Dict:
    """{algorithm: {kind: {"params": ..., "avg_rank": ..., "scores": [...]}}} from tuning rows."""
    keys = defaultdict(list)  # (alg, kind, inst, params) -> keys (lower is better)
    for r in rows:
        t = r["task"]
        sign = 1.0 if r["sense"] == "min" else -1.0
        v = sign * r["best_value"] if r["feasible"] else np.inf
        keys[(t["algorithm"], t["kind"], t["instance"], t["params"])].append(v)
    out: Dict = {}
    for alg, grid in GRIDS.items():
        pj = [params_json(p) for p in grid]
        for kind in {k[1] for k in keys if k[0] == alg}:
            insts = sorted({k[2] for k in keys if k[0] == alg and k[1] == kind})
            ranks = []
            for inst in insts:
                means = [np.mean(keys[(alg, kind, inst, p)]) if keys.get((alg, kind, inst, p)) else np.inf
                         for p in pj]
                ranks.append(rankdata(means))
            avg = np.mean(ranks, axis=0)
            best = int(np.argmin(avg))  # first minimum = first in grid order
            out.setdefault(alg, {})[kind] = {
                "params": grid[best], "avg_rank": float(avg[best]), "instances": insts,
                "scores": [{"params": g, "avg_rank": float(a)} for g, a in zip(grid, avg)],
            }
    return out


def tune(kinds, out: Path, workers: int, runs: int = TUNING_RUNS) -> Dict:
    rows = run_tasks(tuning_tasks(kinds, runs), out, workers, {"stage": "tuning", "kinds": list(kinds)})
    chosen = select(rows)
    path = out / "tuned.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    for alg, by_kind in chosen.items():
        previous.setdefault(alg, {}).update(by_kind)
    path.write_text(json.dumps(previous, indent=2, sort_keys=True))
    return previous


def tuned_params(path: Path, algorithm: str, kind: str) -> Dict:
    """Parameters for ``algorithm`` on ``kind`` from a tuned.json (ablations use DVOA's)."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text())
    base = algorithm[:-5] if algorithm.endswith("-nols") else algorithm
    if base.startswith("dvoa"):
        base = "dvoa"
    return dict(data.get(base, {}).get(kind, {}).get("params", {}))
