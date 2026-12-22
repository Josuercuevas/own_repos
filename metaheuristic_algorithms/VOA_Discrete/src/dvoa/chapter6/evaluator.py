"""Budgeted evaluation: counts function evaluations (FEs), tracks the best feasible solution.

The search always *minimises* a scalar key: ``value`` for minimisation problems, ``-value``
for maximisation problems, plus ``BIG * penalty`` for infeasible solutions, so every
infeasible solution ranks below every feasible one. Reported results use ``value`` of the best
*feasible* permutation actually evaluated.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .problems import PermutationProblem


class BudgetExhausted(RuntimeError):
    pass


class Evaluator:
    def __init__(self, problem: PermutationProblem, max_fes: int, n_checkpoints: int = 50):
        if max_fes < 1:
            raise ValueError("max_fes must be >= 1")
        self.problem, self.max_fes = problem, int(max_fes)
        self.fes = 0
        self.best_value: Optional[float] = None
        self.best_perm: Optional[np.ndarray] = None
        self.sign = 1.0 if problem.sense == "min" else -1.0
        cps = np.unique(np.geomspace(1, max_fes, n_checkpoints).astype(int))
        self._checkpoints = sorted(set(cps.tolist()) | {self.max_fes})
        self._next_cp = 0
        self.trace: List[Tuple[int, Optional[float]]] = []

    @property
    def remaining(self) -> int:
        return self.max_fes - self.fes

    def _big(self, value: np.ndarray) -> float:
        """Weight of one unit of constraint violation. A fixed per-problem weight keeps the
        order of infeasible solutions consistent across batches; penalties are >= 1 (integer
        resources), so any weight larger than the range of values ranks every infeasible
        solution below every feasible one."""
        w = getattr(self.problem, "penalty_weight", None)
        return w if w is not None else 1.0 + 2.0 * float(np.abs(value).max(initial=0.0)) + 1e6

    def evaluate(self, perms: np.ndarray) -> np.ndarray:
        """Evaluate a batch of permutations; returns the minimisation keys."""
        perms = np.asarray(perms)
        m = len(perms)
        if m == 0:
            return np.empty(0)
        if m > self.remaining:
            raise BudgetExhausted(f"batch of {m} exceeds the {self.remaining} remaining FEs")
        if perms.shape[1] != self.problem.n:
            raise ValueError(f"expected permutations of length {self.problem.n}")
        value, penalty = self.problem.evaluate(perms)
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("non-finite objective value")
        feasible = penalty <= 0
        self._check_reference(value[feasible])
        # Best feasible value after each evaluation of the batch, so that convergence
        # checkpoints are read at their exact FE count.
        signed = np.where(feasible, self.sign * value, np.inf)
        prefix = np.minimum.accumulate(signed)
        prior = np.inf if self.best_value is None else self.sign * self.best_value
        running = np.minimum(prefix, prior)
        start = self.fes
        while self._next_cp < len(self._checkpoints) and self._checkpoints[self._next_cp] <= start + m:
            cp = self._checkpoints[self._next_cp]
            r = running[cp - start - 1]
            self.trace.append((cp, None if np.isinf(r) else float(self.sign * r)))
            self._next_cp += 1
        if feasible.any():
            best = int(np.argmin(signed))
            if self.best_value is None or signed[best] < prior:
                self.best_value = float(value[best])
                self.best_perm = perms[best].copy()
        self.fes += m
        return self.sign * value + self._big(value) * penalty

    def _check_reference(self, feasible_values: np.ndarray) -> None:
        """A feasible solution better than a proven optimum means a bug: stop loudly."""
        if not self.problem.exact_reference or feasible_values.size == 0:
            return
        bk = self.problem.best_known
        tol = 1e-6 * max(1.0, abs(bk))
        best = feasible_values.min() if self.problem.sense == "min" else feasible_values.max()
        if self.sign * (best - bk) < -tol:
            raise AssertionError(f"{self.problem.name}: feasible value {best} beats the proven optimum {bk}")

    @property
    def gap_percent(self) -> Optional[float]:
        """Relative distance to the best known value, in percent (positive = worse)."""
        bk = self.problem.best_known
        if self.best_value is None or bk is None or bk == 0:
            return None
        return 100.0 * self.sign * (self.best_value - bk) / abs(bk)
