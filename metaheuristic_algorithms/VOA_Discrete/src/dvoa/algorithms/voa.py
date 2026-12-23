"""Discrete Virus Optimization Algorithm (DVOA).

DVOA extends the Virus Optimization Algorithm (VOA; Liang & Cuevas Juarez 2016) to permutation and
assignment problems. It keeps VOA's structure and replaces the continuous replication formulas by
problem moves:

* Population of viruses ranked by quality; the best ``n_strong`` are *strong*, the rest *common*.
* Replication: each strong virus produces ``growth_strong`` new viruses by a *small* random change
  of strength ``max(1, round(kick_strong / intensity))`` (exploitation; as in VOA, the strong
  viruses' step shrinks as the intensity grows); each common virus produces ``growth_common`` new
  viruses by a *large* change of strength ``kick_common`` (exploration). A change of strength k is
  k random moves of the problem's kick neighbourhood (``Problem.perturb``). Each new virus is
  improved by the problem's local search (memetic variant; ``local_search=False`` disables it).
* Intensity: increased by one whenever the mean quality of the strong viruses did not improve in
  an iteration, so the strong viruses' changes shrink while the search stagnates.
* Antivirus (``antivirus``): a random number of common viruses is removed, the worst first.
* Restart: after ``patience`` consecutive iterations without improvement of the strong viruses,
  only the strong viruses survive, the population is refilled to ``n_initial`` with large changes
  (strength ``kick_common``) of the best virus, and the intensity returns to 1.
* Population limit: when the population exceeds ``max_population`` only the best ``n_initial``
  survive.

Differences from the continuous VOA are listed in docs/ALGORITHM.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

import numpy as np

from ..problems.base import Problem
from .base import Budget, BudgetExhausted, Population, RunResult, finish


def antivirus(keys_sorted: np.ndarray, n_strong: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    """VOA's antivirus: remove ``amount ~ U{0, ..., population - strong}`` common viruses, first
    those worse than or equal to the population mean (worst first), then randomly chosen better
    ones. Strong viruses are never removed. ``keys_sorted`` must be ascending (lower is better).
    Returns (keep mask, number removed)."""
    m = keys_sorted.shape[0]
    s = min(n_strong, m)
    keep = np.ones(m, dtype=bool)
    amount = int(rng.integers(0, m - s, endpoint=True))
    if amount == 0:
        return keep, 0
    common = np.arange(s, m)
    worse_mask = keys_sorted[common] >= keys_sorted.mean()
    worse, better = common[worse_mask], common[~worse_mask]
    if worse.size >= amount:
        kill = worse[worse.size - amount:]
    else:
        kill = np.concatenate([worse, rng.choice(better, amount - worse.size, replace=False)])
    keep[kill] = False
    return keep, amount


@dataclass(frozen=True)
class DVOAConfig:
    n_initial: int = 10
    n_strong: int = 3
    growth_strong: int = 4
    growth_common: int = 1
    kick_strong: int = 4
    kick_common: int = 8
    max_population: int = 40
    patience: int = 8
    use_intensity: bool = True     # ablation switch
    use_antivirus: bool = True     # ablation switch
    use_restart: bool = True       # ablation switch

    def __post_init__(self):
        if min(self.n_initial, self.n_strong, self.growth_strong, self.kick_strong, self.kick_common,
               self.patience) < 1:
            raise ValueError("n_initial, n_strong, growth_strong, kick strengths and patience must be >= 1")
        if self.growth_common < 0:
            raise ValueError("growth_common must be >= 0")
        if self.max_population < self.n_initial:
            raise ValueError("max_population must be >= n_initial")


class DVOA:
    name = "dvoa"

    def __init__(self, config: DVOAConfig = DVOAConfig(), local_search: bool = True, name: str = "dvoa"):
        self.config = config
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        budget = Budget(problem, max_evals, self.local_search)
        pop = Population()
        intensity, stall, prev, iterations, restarts, resets = 1, 0, np.inf, 0, 0, 0
        try:
            for _ in range(c.n_initial):
                pop.add(*budget.submit(problem.random_solution(rng)))
            pop.sort()
            while budget.remaining > 0:
                iterations += 1
                s = min(c.n_strong, len(pop))
                k_strong = max(1, int(round(c.kick_strong / intensity))) if c.use_intensity else c.kick_strong
                parents = [(i, c.growth_strong, k_strong) for i in range(s)]
                parents += [(i, c.growth_common, c.kick_common) for i in range(s, len(pop))]
                new = []
                for i, growth, k in parents:
                    for _ in range(growth):
                        new.append(budget.submit(problem.perturb(pop.sols[i], k, rng)))
                for sol, key in new:
                    pop.add(sol, key)
                pop.sort()
                strong_mean = float(np.mean(pop.keys[:s]))
                if strong_mean < prev:
                    stall = 0
                else:
                    stall += 1
                    if c.use_intensity:
                        intensity += 1
                prev = strong_mean
                if c.use_antivirus:
                    keep, _ = antivirus(np.asarray(pop.keys), s, rng)
                    pop.keep(keep)
                if c.use_restart and stall >= c.patience:
                    pop.truncate(s)
                    while len(pop) < c.n_initial:
                        pop.add(*budget.submit(problem.perturb(pop.sols[0], c.kick_common, rng)))
                    pop.sort()
                    intensity, stall, prev = 1, 0, np.inf
                    restarts += 1
                if len(pop) > c.max_population:
                    pop.truncate(c.n_initial)
                    resets += 1
        except BudgetExhausted:
            pass
        return finish(self.name, budget, {"config": asdict(c), "local_search": self.local_search,
                                          "iterations": iterations, "final_intensity": intensity,
                                          "restarts": restarts, "population_resets": resets})
