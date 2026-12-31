"""Baseline algorithms. They use the same problem interface, local search, kick moves and budget
as DVOA, so that differences in results come from the search strategy alone.

* ``MLS``: multi-start local search (random solution + local search, repeated). Any population
  method that does not beat it adds nothing over restarts.
* ``ILS``: iterated local search (Lourenco, Martin & Stuetzle 2003): kick the current solution,
  apply local search, accept the result if it is not worse; restart from a random solution after
  ``restart_after`` evaluations without improvement of the current solution.
* ``MA``: steady-state memetic (genetic) algorithm (Moscato 1989; Merz & Freisleben 2000; Prins
  2004): binary tournament selection, problem-specific crossover, kick mutation with probability
  ``p_mutation``, local search. Survival ``replace_worst``: the child replaces the worst member if
  it is better and not a duplicate. Survival ``immune``: the population grows by ``offspring``
  children and is then reduced by quality and diversity, with tournaments on the same score
  (Vidal et al. 2012); this is the same rule as DVOA's immune system, so that DVOA's advantage
  cannot come from population management alone.
* ``SA``: simulated annealing over local optima (Metropolis acceptance, geometric cooling).
* ``LAHC``: late-acceptance hill climbing over local optima (Burke & Bykov 2017).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..problems.base import Problem
from .base import Budget, BudgetExhausted, Population, RunResult, finish
from .voa import DistanceCache, biased_fitness, immune_cull


class MLS:
    def __init__(self, local_search: bool = True, name: str = "mls"):
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        budget = Budget(problem, max_evals, self.local_search)
        try:
            while True:
                budget.submit(problem.random_solution(rng))
        except BudgetExhausted:
            pass
        return finish(self.name, budget, {"local_search": self.local_search})


@dataclass(frozen=True)
class ILSConfig:
    kick: int = 3
    restart_after: int = 0  # 0 = never restart

    def __post_init__(self):
        if self.kick < 1 or self.restart_after < 0:
            raise ValueError("kick must be >= 1 and restart_after >= 0")


class ILS:
    def __init__(self, config: ILSConfig = ILSConfig(), local_search: bool = True, name: str = "ils"):
        self.config = config
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        budget = Budget(problem, max_evals, self.local_search)
        restarts = 0
        try:
            cur, cur_key = budget.submit(problem.random_solution(rng))
            stall = 0
            while True:
                cand, key = budget.submit(problem.perturb(cur, c.kick, rng))
                if key < cur_key:
                    stall = 0
                else:
                    stall += 1
                if key <= cur_key:
                    cur, cur_key = cand, key
                if c.restart_after and stall >= c.restart_after:
                    cur, cur_key = budget.submit(problem.random_solution(rng))
                    stall, restarts = 0, restarts + 1
        except BudgetExhausted:
            pass
        return finish(self.name, budget, {"config": asdict(c), "local_search": self.local_search,
                                          "restarts": restarts})


@dataclass(frozen=True)
class MAConfig:
    population: int = 20
    p_mutation: float = 0.2
    kick: int = 3
    survival: str = "replace_worst"  # or "immune": grow to population + offspring, then cull by
                                     # quality + diversity (same rule as DVOA's immune survival)
    offspring: int = 40              # generation size before an immune cull
    n_close: int = 5

    def __post_init__(self):
        if self.population < 2 or not 0 <= self.p_mutation <= 1 or self.kick < 1:
            raise ValueError("population >= 2, 0 <= p_mutation <= 1, kick >= 1")
        if self.survival not in ("replace_worst", "immune") or self.offspring < 1:
            raise ValueError("survival must be 'replace_worst' or 'immune'; offspring >= 1")


class MA:
    def __init__(self, config: MAConfig = MAConfig(), local_search: bool = True, name: str = "ma"):
        self.config = config
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        budget = Budget(problem, max_evals, self.local_search)
        pop = Population()
        replaced = 0
        try:
            tries = 0
            while len(pop) < c.population and tries < 10 * c.population:
                pop.add(*budget.submit(problem.random_solution(rng)))
                tries += 1
            pop.sort()
            n_elite = max(1, c.population // 5)
            bf = None
            if c.survival == "immune":
                dcache = DistanceCache(problem)
            while True:
                m = len(pop)
                if c.survival == "immune" and bf is None:
                    bf = biased_fitness(np.asarray(pop.keys, dtype=float),
                                        dcache.matrix(pop.sols),
                                        np.ones(m, dtype=bool), n_elite, c.n_close)

                def tournament():
                    i, j = rng.integers(m, size=2)
                    if bf is not None:
                        return pop.sols[i if bf[i] <= bf[j] else j]
                    return pop.sols[min(i, j)]  # population sorted: lower index is better

                child = problem.crossover(tournament(), tournament(), rng)
                if rng.random() < c.p_mutation:
                    child = problem.perturb(child, c.kick, rng)
                child, key = budget.submit(child)
                if c.survival == "immune":
                    if pop.add(child, key):
                        pop.sort()
                        replaced += 1
                        bf = None  # scores change with every new member (distances are cached)
                        if len(pop) >= c.population + c.offspring:
                            immune_cull(pop, c.population, 1, n_elite, c.n_close, dcache)
                    continue
                if key < pop.keys[-1] and child.tobytes() not in pop._seen:
                    pop.keep([True] * (m - 1) + [False])
                    pop.add(child, key)
                    pop.sort()
                    replaced += 1
        except BudgetExhausted:
            pass
        return finish(self.name, budget, {"config": asdict(c), "local_search": self.local_search,
                                          "replacements": replaced})


@dataclass(frozen=True)
class SAConfig:
    kick: int = 3
    t0: float = 0.01      # initial temperature as a fraction of |key| of the first local optimum
    t_end: float = 0.001  # final temperature as a fraction of the initial one

    def __post_init__(self):
        if self.kick < 1 or self.t0 <= 0 or not 0 < self.t_end < 1:
            raise ValueError("kick >= 1, t0 > 0, 0 < t_end < 1")


class SA:
    """Simulated annealing over local optima (Kirkpatrick et al. 1983; as an acceptance rule of
    iterated local search, Lourenco et al. 2003): kick + local search, the candidate is accepted
    if not worse, or else with probability exp(-delta / T); T decreases geometrically from
    ``t0 * |key|`` to ``t_end`` times that over the budget. Infeasible keys are never accepted
    over feasible ones."""

    def __init__(self, config: SAConfig = SAConfig(), local_search: bool = True, name: str = "sa"):
        self.config = config
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        budget = Budget(problem, max_evals, self.local_search)
        accepted_worse = 0
        try:
            cur, cur_key = budget.submit(problem.random_solution(rng))
            T0 = c.t0 * max(1.0, abs(cur_key) if np.isfinite(cur_key) and cur_key < problem.infeasible_offset
                            else 1.0)
            alpha = c.t_end ** (1.0 / max(1, max_evals))
            T = T0
            while True:
                cand, key = budget.submit(problem.perturb(cur, c.kick, rng))
                delta = key - cur_key
                if delta <= 0:
                    cur, cur_key = cand, key
                elif cur_key < problem.infeasible_offset <= key:
                    pass
                elif rng.random() < np.exp(-delta / max(T, 1e-12)):
                    cur, cur_key = cand, key
                    accepted_worse += 1
                T *= alpha
        except BudgetExhausted:
            pass
        return finish(self.name, budget, {"config": asdict(c), "local_search": self.local_search,
                                          "accepted_worse": accepted_worse})


@dataclass(frozen=True)
class LAHCConfig:
    kick: int = 3
    history: int = 50

    def __post_init__(self):
        if self.kick < 1 or self.history < 1:
            raise ValueError("kick >= 1, history >= 1")


class LAHC:
    """Late-acceptance hill climbing over local optima (Burke & Bykov 2017): kick + local search;
    the candidate is accepted if it is not worse than the current solution or than the current
    solution ``history`` steps ago."""

    def __init__(self, config: LAHCConfig = LAHCConfig(), local_search: bool = True, name: str = "lahc"):
        self.config = config
        self.local_search = local_search
        self.name = name

    def run(self, problem: Problem, max_evals: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        budget = Budget(problem, max_evals, self.local_search)
        try:
            cur, cur_key = budget.submit(problem.random_solution(rng))
            hist = np.full(c.history, cur_key)
            t = 0
            while True:
                cand, key = budget.submit(problem.perturb(cur, c.kick, rng))
                v = t % c.history
                if key <= cur_key or key <= hist[v]:
                    cur, cur_key = cand, key
                hist[v] = cur_key
                t += 1
        except BudgetExhausted:
            pass
        return finish(self.name, budget, {"config": asdict(c), "local_search": self.local_search})
