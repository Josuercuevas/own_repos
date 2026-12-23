"""Budgeted objective wrapper.

The :class:`Problem` is the single place where function evaluations (FEs) happen. It
  * counts every evaluation and refuses to exceed the FE budget (the stopping criterion of
    the dissertation's experiments),
  * keeps the best solution ever evaluated, independently of what the optimiser does with
    its population, so the reported result is always a point that was really evaluated,
  * records a convergence trace (best error vs. FEs) at log-spaced checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .benchmarks import Benchmark, shifted


class BudgetExhausted(RuntimeError):
    """Raised when an optimiser asks for more evaluations than the budget allows."""


@dataclass
class Problem:
    benchmark: Benchmark
    dim: int
    max_fes: int
    shift: Optional[np.ndarray] = None
    n_checkpoints: int = 60

    fes: int = field(default=0, init=False)
    best_f: float = field(default=np.inf, init=False)
    best_x: Optional[np.ndarray] = field(default=None, init=False)
    trace: List[Tuple[int, float]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.dim < 2:
            raise ValueError("dim must be >= 2")
        if self.shift is not None and not self.benchmark.shift_safe:
            raise ValueError(f"{self.benchmark.key} cannot be location-shifted")
        if self.max_fes < 1:
            raise ValueError("max_fes must be >= 1")
        self._func = shifted(self.benchmark, self.shift)
        self.lower = np.full(self.dim, float(self.benchmark.lower))
        self.upper = np.full(self.dim, float(self.benchmark.upper))
        self.f_opt = self.benchmark.optimum_f(self.dim)
        cps = np.unique(np.geomspace(1, self.max_fes, self.n_checkpoints).astype(np.int64))
        self._checkpoints = sorted(set(int(c) for c in cps) | {int(self.max_fes)})
        self._next_cp = 0

    @property
    def remaining(self) -> int:
        return self.max_fes - self.fes

    @property
    def best_error(self) -> float:
        return abs(self.best_f - self.f_opt)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate a batch ``X`` of shape (m, dim). Counts m FEs."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"expected shape (m, {self.dim}), got {X.shape}")
        m = X.shape[0]
        if m > self.remaining:
            raise BudgetExhausted(f"requested {m} FEs, only {self.remaining} left")
        if np.any(X < self.lower) or np.any(X > self.upper):
            raise ValueError("candidate outside the search domain")
        F = np.asarray(self._func(X), dtype=float)
        # +inf is a legitimate value: the true objective exceeds the float64 range (e.g. the product
        # term of Schwefel 2.22 at 1000D, ~1e1300 at random points). It ranks worst, as in IEEE /
        # MATLAB arithmetic. Only NaN (an undefined value) is an error. Runs that never produce
        # +inf are unaffected by this rule.
        if np.any(np.isnan(F)) or np.any(F == -np.inf):
            raise FloatingPointError("objective returned NaN or -inf")
        tol = 1e-9 * max(1.0, abs(self.f_opt))
        if F.min() < self.f_opt - tol:
            raise AssertionError(f"value {F.min()!r} below the known optimum {self.f_opt!r}: "
                                 "the benchmark definition or shift is inconsistent")
        i = int(np.argmin(F))
        if F[i] < self.best_f:
            self.best_f, self.best_x = float(F[i]), X[i].copy()
        self.fes += m
        while self._next_cp < len(self._checkpoints) and self.fes >= self._checkpoints[self._next_cp]:
            self.trace.append((int(self.fes), self.best_error))
            self._next_cp += 1
        return F
