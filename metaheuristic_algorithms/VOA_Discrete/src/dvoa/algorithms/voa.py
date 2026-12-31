"""Discrete Virus Optimization Algorithm (DVOA).

DVOA extends the Virus Optimization Algorithm (VOA; Liang & Cuevas Juarez 2016) to permutation and
assignment problems. Every new virus is improved by the problem's local search (memetic design).

* Population of viruses ranked by quality; the best ``n_strong`` are *strong*, the rest *common*.
* Replication. Each strong virus produces ``growth_strong`` new viruses, each common virus
  ``growth_common``. A common virus replicates by a large random change (``kick_common`` moves of
  the problem's kick neighbourhood). A strong virus replicates either by a small change or, with
  probability ``p``, by *co-infection*: it combines with a partner virus through the problem's
  recombination operator.
* Adaptive co-infection. ``p`` follows the success of the two replication modes of the strong
  viruses (share of offspring better than their parent, exponential moving averages; probability
  matching, Thierens 2005), bounded to [p_min, 1 - p_min].
* Intensity. Increased by one whenever the mean quality of the strong viruses did not improve in
  an iteration; the small change of the strong viruses shrinks with it,
  ``round(kick_strong / intensity)`` moves, as in VOA.
* Basin floor. A change that is too small is undone by the local search, which returns the parent
  itself and wastes the evaluation. When that happens the parent's minimum change grows by one
  move, so the strong change is ``max(floor of the virus, round(kick_strong / intensity))``.
* Plateau drift. Among viruses of equal quality the newest ranks first, so an equally good new
  virus takes the place of its parent.
* Immune system (antivirus). When the population exceeds ``max_population`` it is reduced to
  ``n_initial``, removing one virus at a time, the one with the worst quality-and-diversity score:
  quality rank plus (1 - n_strong / m) times the diversity rank, diversity being the mean
  distance (``Problem.distance``) to the ``n_close`` nearest viruses (Vidal et al. 2012). Strong
  viruses are never removed. Co-infection partners are chosen by binary tournament on the same
  score, so strong viruses combine with good *and* different viruses.
* Restart. After ``patience`` consecutive iterations without improvement of the strong viruses,
  only the strong viruses survive, the population is refilled to ``n_initial`` with large changes
  of the best virus, and the intensity returns to 1.

Every component can be switched off (``use_*``) for the ablation study.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..problems.base import Problem
from .base import Budget, BudgetExhausted, Population, RunResult, finish


class DistanceCache:
    """Pairwise distances between solutions, computed once per pair (keyed by content)."""

    def __init__(self, problem: Problem):
        self.problem = problem
        self.d: Dict[Tuple[bytes, bytes], float] = {}

    def matrix(self, sols) -> np.ndarray:
        hs = [x.tobytes() for x in sols]
        m = len(sols)
        D = np.zeros((m, m))
        for i in range(m):
            for j in range(i + 1, m):
                key = (hs[i], hs[j]) if hs[i] < hs[j] else (hs[j], hs[i])
                v = self.d.get(key)
                if v is None:
                    v = self.d[key] = self.problem.distance(sols[i], sols[j])
                D[i, j] = D[j, i] = v
        return D

    def prune(self, sols) -> None:
        alive = {x.tobytes() for x in sols}
        self.d = {k: v for k, v in self.d.items() if k[0] in alive and k[1] in alive}


def biased_fitness(keys: np.ndarray, D: np.ndarray, alive: np.ndarray, n_elite: int,
                   n_close: int) -> np.ndarray:
    """Quality-and-diversity score of every alive solution (lower is better): quality rank plus
    (1 - n_elite / m) times the diversity rank, diversity being the mean distance to the
    ``n_close`` nearest alive solutions (Vidal et al. 2012). Dead entries get +inf."""
    idx = np.flatnonzero(alive)
    m = idx.size
    out = np.full(keys.shape[0], np.inf)
    if m == 0:
        return out
    q = np.empty(m)
    q[np.argsort(keys[idx], kind="stable")] = np.arange(m)
    div = np.zeros(m)
    if m > 1:
        sub = D[np.ix_(idx, idx)] + np.diag(np.full(m, np.inf))
        k = max(1, min(n_close, m - 1))
        div = np.sort(sub, axis=1)[:, :k].mean(axis=1)
    d = np.empty(m)
    d[np.argsort(-div, kind="stable")] = np.arange(m)  # 0 = most distinct
    out[idx] = q + (1.0 - min(n_elite, m) / m) * d
    return out


def immune_cull(pop: Population, target: int, n_protect: int, n_elite: int, n_close: int,
                cache: DistanceCache) -> int:
    """Remove solutions one at a time, the worst quality-and-diversity score first, until
    ``target`` remain; the first ``n_protect`` (best) are never removed. ``pop`` must be sorted.
    Returns the number removed."""
    m = len(pop)
    if m <= target:
        return 0
    keys = np.asarray(pop.keys, dtype=float)
    D = cache.matrix(pop.sols)
    alive = np.ones(m, dtype=bool)
    while alive.sum() > target:
        bf = biased_fitness(keys, D, alive, n_elite, n_close)
        bf[:n_protect] = -np.inf
        bf[~alive] = -np.inf
        alive[int(np.argmax(bf))] = False
    pop.keep(list(alive))
    cache.prune(pop.sols)
    return m - target


@dataclass(frozen=True)
class DVOAConfig:
    n_initial: int = 20
    n_strong: int = 3
    growth_strong: int = 4
    growth_common: int = 1
    kick_strong: int = 4
    kick_common: int = 8
    max_population: int = 40
    patience: int = 8
    p_recomb: float = 0.5          # initial co-infection probability of a strong replication
    adapt_rate: float = 0.1        # weight of the newest outcome in the success estimates
    p_min: float = 0.1             # bounds [p_min, 1 - p_min] of the adapted probability
    n_close: int = 5               # neighbours used for the diversity of a virus
    # components (ablation switches)
    use_coinfection: bool = True   # off: strong viruses replicate by small changes only
    use_adaptation: bool = True    # off: co-infection probability fixed at p_recomb
    use_immune: bool = True        # off: the best n_initial survive; partners chosen uniformly
    use_intensity: bool = True     # off: strong change fixed at kick_strong
    use_basin: bool = True         # off: no basin floor
    use_drift: bool = True         # off: among equal viruses the older ranks first
    use_restart: bool = True       # off: no stagnation restart

    def __post_init__(self):
        if min(self.n_initial, self.n_strong, self.growth_strong, self.kick_strong, self.kick_common,
               self.patience, self.n_close) < 1:
            raise ValueError("sizes, kick strengths, patience and n_close must be >= 1")
        if self.growth_common < 0:
            raise ValueError("growth_common must be >= 0")
        if self.max_population < self.n_initial or self.n_initial <= self.n_strong:
            raise ValueError("need n_strong < n_initial <= max_population")
        if not 0.0 <= self.p_recomb <= 1.0 or not 0.0 <= self.p_min < 0.5:
            raise ValueError("p_recomb must be in [0, 1] and p_min in [0, 0.5)")
        if not 0.0 < self.adapt_rate <= 1.0:
            raise ValueError("adapt_rate must be in (0, 1]")


class DVOA:
    name = "dvoa"

    def __init__(self, config: DVOAConfig = DVOAConfig(), local_search: bool = True, name: str = "dvoa"):
        self.config = config
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        newer = c.use_drift
        budget = Budget(problem, max_evals, self.local_search)
        pop = Population()
        cache = DistanceCache(problem)
        intensity, stall, prev, iterations, restarts, culls = 1, 0, np.inf, 0, 0, 0
        floor: Dict[bytes, int] = {}             # basin floor of the strong change, per virus
        fallbacks = coinfections = 0
        p = c.p_recomb if c.use_coinfection else 0.0
        succ = {"co": 0.5, "mut": 0.5}           # success rates of the two strong replication modes
        dynamics: List[Tuple[int, int, int, float, float]] = []  # evals, size, intensity, kick, p
        try:
            for _ in range(c.n_initial):
                pop.add(*budget.submit(problem.random_solution(rng)))
            pop.sort(newer)
            while budget.remaining > 0:
                iterations += 1
                m = len(pop)
                s = min(c.n_strong, m)
                k_base = max(1, int(round(c.kick_strong / intensity))) if c.use_intensity else c.kick_strong
                score = None
                if p > 0 and m > 1 and c.use_immune:
                    score = biased_fitness(np.asarray(pop.keys, dtype=float), cache.matrix(pop.sols),
                                           np.ones(m, dtype=bool), s, c.n_close)
                kicks, new = [], []
                for i in range(m):
                    parent, pkey = pop.sols[i], pop.keys[i]
                    if i >= s:
                        for _ in range(c.growth_common):
                            new.append(budget.submit(problem.perturb(parent, c.kick_common, rng)))
                        continue
                    k = max(k_base, floor.get(parent.tobytes(), 1)) if c.use_basin else k_base
                    kicks.append(k)
                    for _ in range(c.growth_strong):
                        if m > 1 and p > 0 and rng.random() < p:
                            j = self._partner(i, m, score, rng)
                            sol, key = budget.submit(problem.crossover(parent, pop.sols[j], rng))
                            new.append((sol, key))
                            coinfections += 1
                            succ["co"] += c.adapt_rate * (float(key < pkey) - succ["co"])
                            continue
                        sol, key = budget.submit(problem.perturb(parent, k, rng))
                        succ["mut"] += c.adapt_rate * (float(key < pkey) - succ["mut"])
                        if c.use_basin and np.array_equal(sol, parent):
                            fallbacks += 1
                            pb = parent.tobytes()
                            floor[pb] = min(c.kick_common, max(floor.get(pb, 1), k) + 1)
                            k = floor[pb]
                        new.append((sol, key))
                if c.use_coinfection and c.use_adaptation:
                    tot = succ["co"] + succ["mut"]
                    p = 0.5 if tot <= 0 else succ["co"] / tot
                    p = min(1.0 - c.p_min, max(c.p_min, p))
                dynamics.append((budget.evals, m, intensity, float(np.mean(kicks)) if kicks else 0.0, p))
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
                if c.use_restart and stall >= c.patience:
                    pop.truncate(s)
                    while len(pop) < c.n_initial:
                        pop.add(*budget.submit(problem.perturb(pop.sols[0], c.kick_common, rng)))
                    pop.sort(newer)
                    intensity, stall, prev = 1, 0, np.inf
                    restarts += 1
                if len(pop) > c.max_population:
                    if c.use_immune:
                        immune_cull(pop, c.n_initial, s, s, c.n_close, cache)
                    else:
                        pop.truncate(c.n_initial)
                    culls += 1
                if floor:
                    floor = {h: f for h, f in floor.items() if h in pop._seen}
                if iterations % 10 == 0:
                    cache.prune(pop.sols)
        except BudgetExhausted:
            pass
        step = max(1, len(dynamics) // 100)
        return finish(self.name, budget, {
            "config": asdict(c), "local_search": self.local_search, "iterations": iterations,
            "final_intensity": intensity, "restarts": restarts, "immune_culls": culls,
            "basin_fallbacks": fallbacks, "coinfections": coinfections,
            "mean_p_coinfection": float(np.mean([d[4] for d in dynamics])) if dynamics else p,
            "dynamics": [list(d) for d in dynamics[::step]]})

    @staticmethod
    def _partner(i: int, m: int, score, rng: np.random.Generator) -> int:
        """Co-infection partner of virus ``i``: binary tournament on the quality-and-diversity
        score (immune system on), else uniform among the other viruses."""
        if score is None:
            j = int(rng.integers(m - 1))
            return j + (j >= i)
        a, b = (int(x) for x in rng.choice(m, size=2, replace=False))
        j = a if score[a] <= score[b] else b
        if j == i:
            j = b if j == a else a
        return j
