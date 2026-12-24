"""Budget accounting and run results shared by all algorithms.

The budget is a number of *solution evaluations*. With local search (the default), one evaluation
is one call of the problem's local search on a new candidate solution, and the candidate is
replaced by the local optimum (Lamarckian). Every algorithm uses the same ``Budget``, the same
local search and the same moves, so that equal budgets mean equal numbers of local-search calls.
Wall-clock time is recorded as well.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..problems.base import Problem


class BudgetExhausted(Exception):
    pass


class Budget:
    def __init__(self, problem: Problem, max_evals: int, local_search: bool = True):
        if max_evals < 1:
            raise ValueError("max_evals must be >= 1")
        self.problem = problem
        self.max_evals = int(max_evals)
        self.use_ls = local_search
        self.evals = 0
        self.best_key = np.inf
        self.best_sol: Optional[np.ndarray] = None
        self.trace: List[Tuple[int, float, float]] = []  # (evals, seconds, best objective)
        self.t0 = time.perf_counter()

    @property
    def remaining(self) -> int:
        return self.max_evals - self.evals

    def submit(self, sol: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.evals >= self.max_evals:
            raise BudgetExhausted
        if self.use_ls:
            sol, key = self.problem.local_search(sol)
        else:
            key = self.problem.key(sol)
        self.evals += 1
        if key < self.best_key:
            self.best_key, self.best_sol = key, sol.copy()
            value, feasible = self.problem.objective(sol)
            if feasible:
                self._check_reference(value)
                self.trace.append((self.evals, time.perf_counter() - self.t0, value))
        return sol, key

    def _check_reference(self, value: float) -> None:
        """A feasible value better than a proven optimum computed under the same conventions
        can only come from a bug in the objective or the local search."""
        p = self.problem
        ref = p.reference
        if p.reference_comparable and ref.status == "optimal" and ref.value is not None:
            tol = 1e-6 * max(1.0, abs(ref.value))
            if p.sign * (value - ref.value) < -tol:
                raise AssertionError(f"{p.name}: feasible value {value} beats the proven optimum {ref.value}")


@dataclass
class RunResult:
    algorithm: str
    kind: str
    instance: str
    sense: str
    best_value: Optional[float]
    feasible: bool
    best_known: Optional[float]
    best_known_status: str
    gap_percent: Optional[float]
    evals: int
    seconds: float
    best_solution: Optional[List[int]]
    trace: List
    info: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


def finish(name: str, budget: Budget, info: Dict) -> RunResult:
    p = budget.problem
    value, feasible = (None, False)
    if budget.best_sol is not None:
        value, feasible = p.objective(budget.best_sol)
    return RunResult(
        algorithm=name, kind=p.kind, instance=p.name, sense=p.sense,
        best_value=value if feasible else None, feasible=bool(feasible),
        best_known=p.best_known, best_known_status=p.reference.status,
        gap_percent=p.gap_percent(value) if feasible else None,
        evals=budget.evals, seconds=time.perf_counter() - budget.t0,
        best_solution=None if budget.best_sol is None else [int(x) for x in budget.best_sol],
        trace=[list(t) for t in budget.trace], info=info,
    )


class Population:
    """Solutions with their keys, kept sorted (stable) and free of exact duplicates."""

    def __init__(self):
        self.sols: List[np.ndarray] = []
        self.keys: List[float] = []
        self._seen = set()

    def __len__(self) -> int:
        return len(self.sols)

    def add(self, sol: np.ndarray, key: float) -> bool:
        h = sol.tobytes()
        if h in self._seen:
            return False
        self._seen.add(h)
        self.sols.append(sol)
        self.keys.append(key)
        return True

    def sort(self, newer_first: bool = False) -> None:
        """Sort by key. Ties keep their order (older first), or with ``newer_first`` the most
        recently added solution comes first, so that equally good new solutions replace old ones
        (drift across plateaus, as the acceptance of equal moves in ILS)."""
        keys = np.asarray(self.keys)
        if newer_first:
            n = len(keys)
            order = (n - 1 - np.argsort(keys[::-1], kind="stable"))
        else:
            order = np.argsort(keys, kind="stable")
        self.sols = [self.sols[i] for i in order]
        self.keys = [self.keys[i] for i in order]

    def keep(self, mask) -> None:
        self.sols = [s for s, k in zip(self.sols, mask) if k]
        self.keys = [f for f, k in zip(self.keys, mask) if k]
        self._seen = {s.tobytes() for s in self.sols}

    def truncate(self, n: int) -> None:
        self.keep([i < n for i in range(len(self.sols))])
