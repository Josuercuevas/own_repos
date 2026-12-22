"""Baseline algorithms. They use the same problem interface, local search, kick moves and budget
as DVOA, so that differences in results come from the search strategy alone.

* ``MLS``: multi-start local search (random solution + local search, repeated). Any population
  method that does not beat it adds nothing over restarts.
* ``ILS``: iterated local search (Lourenco, Martin & Stuetzle 2003): kick the current solution,
  apply local search, accept the result if it is not worse; restart from a random solution after
  ``restart_after`` evaluations without improvement of the current solution.
* ``MA``: steady-state memetic (genetic) algorithm (Moscato 1989; Merz & Freisleben 2000; Prins
  2004): binary tournament selection, problem-specific crossover, kick mutation with probability
  ``p_mutation``, local search, and the child replaces the worst member if it is better and not
  a duplicate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..problems.base import Problem
from .base import Budget, BudgetExhausted, Population, RunResult, finish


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

    def __post_init__(self):
        if self.population < 2 or not 0 <= self.p_mutation <= 1 or self.kick < 1:
            raise ValueError("population >= 2, 0 <= p_mutation <= 1, kick >= 1")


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
            while True:
                m = len(pop)

                def tournament():
                    i, j = rng.integers(m, size=2)
                    return pop.sols[min(i, j)]  # population sorted: lower index is better

                child = problem.crossover(tournament(), tournament(), rng)
                if rng.random() < c.p_mutation:
                    child = problem.perturb(child, c.kick, rng)
                child, key = budget.submit(child)
                if key < pop.keys[-1] and child.tobytes() not in pop._seen:
                    pop.keep([True] * (m - 1) + [False])
                    pop.add(child, key)
                    pop.sort()
                    replaced += 1
        except BudgetExhausted:
            pass
        return finish(self.name, budget, {"config": asdict(c), "local_search": self.local_search,
                                          "replacements": replaced})
