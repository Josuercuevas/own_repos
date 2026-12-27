"""Discrete Virus Optimization Algorithm (DVOA).

DVOA extends the Virus Optimization Algorithm (VOA; Liang & Cuevas Juarez 2016) to permutation and
assignment problems. It keeps VOA's structure and replaces the continuous replication formulas by
problem moves; every new virus is improved by the problem's local search (memetic algorithm).

* Population of viruses ranked by quality; the best ``n_strong`` are *strong*, the rest *common*.
* Replication: each strong virus produces ``growth_strong`` new viruses by a *small* random change
  and each common virus ``growth_common`` new viruses by a *large* change of ``kick_common`` random
  moves of the problem's kick neighbourhood (``Problem.perturb``).
* Intensity: increased by one whenever the mean quality of the strong viruses did not improve in
  an iteration. As in VOA, the strong viruses' change shrinks with it:
  ``round(kick_strong / intensity)`` moves.
* Basin floor (discrete adaptation of the intensity rule, ``kick_floor="basin"``): a change that
  is too small is undone by the local search, which returns the parent itself and wastes the
  evaluation. When that happens, the parent's minimum change grows by one move, so the strong
  change is ``max(floor of the virus, round(kick_strong / intensity))``.
* Ties (``ties="newer"``): among viruses of equal quality the newest ranks first, so an equally
  good new virus takes the place of its parent (the search drifts across plateaus, as iterated
  local search does when it accepts equal moves).
* Co-infection (``p_recomb``): when a strong virus replicates, with probability ``p_recomb`` the
  new virus combines it with another virus of the population (chosen at random) by the
  problem's recombination operator, instead of a small random change; then local search.
* Antivirus (``antivirus``): a random number of common viruses is removed. With
  ``antivirus_mode="immune"`` the immune system recognises viruses that are both poor and alike
  others: each common virus is scored by its quality rank plus its similarity rank (distance to
  its nearest other virus, ``Problem.distance``) and the highest scores are removed first.
  Otherwise (``"voa"``, ``"worse"``) the worst are removed first.
* Restart: after ``patience`` consecutive iterations without improvement of the strong viruses,
  only the strong viruses survive, the population is refilled to ``n_initial`` with large changes
  of the best virus, and the intensity returns to 1.
* Population limit: when the population exceeds ``max_population`` only the best ``n_initial``
  survive.

``kick_floor="none"`` and ``ties="older"`` give the first version of DVOA (the literal
translation of VOA's intensity rule); docs/ALGORITHM.md explains why it was changed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..problems.base import Problem
from .base import Budget, BudgetExhausted, Population, RunResult, finish


def antivirus(keys_sorted: np.ndarray, n_strong: int, rng: np.random.Generator,
              mode: str = "voa") -> Tuple[np.ndarray, int]:
    """VOA's antivirus: remove ``amount ~ U{0, ..., population - strong}`` common viruses, first
    those worse than or equal to the population mean (worst first), then randomly chosen better
    ones. Strong viruses are never removed. ``keys_sorted`` must be ascending (lower is better).
    With ``mode="worse"`` the amount is drawn from U{0, ..., number of common viruses worse than or
    equal to the mean}, so only below-average viruses are ever removed.
    Returns (keep mask, number removed)."""
    m = keys_sorted.shape[0]
    s = min(n_strong, m)
    keep = np.ones(m, dtype=bool)
    common = np.arange(s, m)
    worse_mask = keys_sorted[common] >= keys_sorted.mean()
    worse, better = common[worse_mask], common[~worse_mask]
    upper = m - s if mode == "voa" else worse.size
    amount = int(rng.integers(0, upper, endpoint=True))
    if amount == 0:
        return keep, 0
    if worse.size >= amount:
        kill = worse[worse.size - amount:]
    else:
        kill = np.concatenate([worse, rng.choice(better, amount - worse.size, replace=False)])
    keep[kill] = False
    return keep, amount


def immune_antivirus(pop, n_strong: int, rng: np.random.Generator, problem: Problem) -> Tuple[np.ndarray, int]:
    """Antivirus with immune recognition. Amount ~ U{0, ..., population - strong} as in VOA; the
    common viruses removed are those with the highest quality rank + similarity rank, where the
    similarity rank orders viruses by the distance to their nearest other virus (closest first).
    Strong viruses are never removed. ``pop`` must be sorted (best first)."""
    m = len(pop)
    s = min(n_strong, m)
    keep = np.ones(m, dtype=bool)
    amount = int(rng.integers(0, m - s, endpoint=True)) if m > s else 0
    if amount == 0:
        return keep, 0
    near = np.full(m, np.inf)
    for i in range(m):
        for j in range(i + 1, m):
            d = problem.distance(pop.sols[i], pop.sols[j])
            near[i] = min(near[i], d)
            near[j] = min(near[j], d)
    sim_rank = np.empty(m)
    sim_rank[np.argsort(-near, kind="stable")] = np.arange(m)  # 0 = most distinct
    score = np.arange(m) + sim_rank                             # quality rank: 0 = best
    common = np.arange(s, m)
    kill = common[np.argsort(-score[common], kind="stable")[:amount]]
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
    antivirus_mode: str = "immune" # "immune": quality + similarity; "voa": U{0..|common|} worst first;
                                   # "worse": U{0..|common worse than mean|} worst first
    p_recomb: float = 0.5          # probability that a strong replication is a co-infection
    kick_floor: str = "basin"      # "basin": basin floor of the strong change; "none": first version
    ties: str = "newer"            # "newer": newest first among equal keys; "older": first version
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
        if self.antivirus_mode not in ("voa", "worse", "immune"):
            raise ValueError("antivirus_mode must be 'voa', 'worse' or 'immune'")
        if not 0.0 <= self.p_recomb <= 1.0:
            raise ValueError("p_recomb must be in [0, 1]")
        if self.kick_floor not in ("none", "basin"):
            raise ValueError("kick_floor must be 'none' or 'basin'")
        if self.ties not in ("older", "newer"):
            raise ValueError("ties must be 'older' or 'newer'")


class DVOA:
    name = "dvoa"

    def __init__(self, config: DVOAConfig = DVOAConfig(), local_search: bool = True, name: str = "dvoa"):
        self.config = config
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        newer = c.ties == "newer"
        budget = Budget(problem, max_evals, self.local_search)
        pop = Population()
        intensity, stall, prev, iterations, restarts, resets = 1, 0, np.inf, 0, 0, 0
        floor: Dict[bytes, int] = {}  # minimum strong change of a virus (basin floor)
        fallbacks = 0                 # offspring that the local search returned to their parent
        coinfections = 0
        dynamics: List[Tuple[int, int, int, float]] = []  # (evals, population, intensity, mean strong kick)
        try:
            for _ in range(c.n_initial):
                pop.add(*budget.submit(problem.random_solution(rng)))
            pop.sort(newer)
            while budget.remaining > 0:
                iterations += 1
                s = min(c.n_strong, len(pop))
                k_base = max(1, int(round(c.kick_strong / intensity))) if c.use_intensity else c.kick_strong
                kicks = []
                new = []
                for i in range(len(pop)):
                    parent = pop.sols[i]
                    if i < s:
                        n = c.growth_strong
                        k = max(k_base, floor.get(parent.tobytes(), 1)) if c.kick_floor == "basin" else k_base
                        kicks.append(k)
                    else:
                        n, k = c.growth_common, c.kick_common
                    for _ in range(n):
                        if i < s and len(pop) > 1 and c.p_recomb > 0 and rng.random() < c.p_recomb:
                            j = int(rng.integers(len(pop) - 1))
                            j += j >= i
                            new.append(budget.submit(problem.crossover(parent, pop.sols[j], rng)))
                            coinfections += 1
                            continue
                        sol, key = budget.submit(problem.perturb(parent, k, rng))
                        if i < s and c.kick_floor == "basin" and np.array_equal(sol, parent):
                            fallbacks += 1
                            pb = parent.tobytes()
                            floor[pb] = min(c.kick_common, max(floor.get(pb, 1), k) + 1)
                            k = floor[pb]
                        new.append((sol, key))
                dynamics.append((budget.evals, len(pop), intensity, float(np.mean(kicks)) if kicks else 0.0))
                for sol, key in new:
                    pop.add(sol, key)
                pop.sort(newer)
                strong_mean = float(np.mean(pop.keys[:s]))
                if strong_mean < prev:
                    stall = 0
                else:
                    stall += 1
                    if c.use_intensity:
                        intensity += 1
                prev = strong_mean
                if c.use_antivirus:
                    if c.antivirus_mode == "immune":
                        keep, _ = immune_antivirus(pop, s, rng, problem)
                    else:
                        keep, _ = antivirus(np.asarray(pop.keys), s, rng, c.antivirus_mode)
                    pop.keep(keep)
                if c.use_restart and stall >= c.patience:
                    pop.truncate(s)
                    while len(pop) < c.n_initial:
                        pop.add(*budget.submit(problem.perturb(pop.sols[0], c.kick_common, rng)))
                    pop.sort(newer)
                    intensity, stall, prev = 1, 0, np.inf
                    restarts += 1
                if len(pop) > c.max_population:
                    pop.truncate(c.n_initial)
                    resets += 1
                if floor:
                    floor = {h: f for h, f in floor.items() if h in pop._seen}
        except BudgetExhausted:
            pass
        step = max(1, len(dynamics) // 100)
        return finish(self.name, budget, {"config": asdict(c), "local_search": self.local_search,
                                          "iterations": iterations, "final_intensity": intensity,
                                          "restarts": restarts, "population_resets": resets,
                                          "basin_fallbacks": fallbacks, "coinfections": coinfections,
                                          "dynamics": [list(d) for d in dynamics[::step]]})
