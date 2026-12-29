"""VOA: the original continuous Virus Optimization Algorithm, NumPy, one run on the CPU.

This is the baseline of the study, implemented as published (Dissertation Ch. 3; Liang & Cuevas,
Engineering Optimization 48(1), 2016). One replication:

1. classify: the population is sorted best-first; the first ``n_strong`` viruses are strong;
2. replicate: every strong virus has ``growth_rate_strong`` children
   ``v ± U(0,1)/intensity · v`` (Eq. 3-2), every common virus ``growth_rate_common`` children
   ``v ± U(0,1) · v`` (Eq. 3-3), with an independent sign and U(0,1) per coordinate;
3. repair: infeasible coordinates are redrawn uniformly in the domain;
4. evaluate the children and pool them with their parents, sorted best-first;
5. exploitation (Sec. 3.3.3.1): ``intensity += 1`` if the mean objective value of the pool did not
   improve on the previous replication's;
6. antivirus (Eq. 3-1): kill ``amount ~ U{0, ..., m - n_strong}`` common viruses, worse-than-
   average ones first (worst first), then random better-than-average ones;
7. population cap (Sec. 3.3.3.2): above ``max_population``, keep the best ``n_initial``.

The run stops when the function-evaluation budget is spent; the last replication is cut to the
budget. docs/DESIGN.md, Sec. 2, discusses every interpretation of the published text.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import List, Optional, Tuple

import numpy as np

from .benchmarks import Benchmark
from .config import VOAConfig
from .result import RunResult, fe_checkpoints


class BudgetExhausted(RuntimeError):
    """An optimiser asked for more function evaluations than the budget allows."""


class Problem:
    """A benchmark instance with a function-evaluation (FE) budget.

    It is the only place where evaluations happen. It counts FEs and refuses to exceed the
    budget, rejects points outside the domain, keeps the best point ever evaluated (independently
    of the optimiser), and records the convergence trace at the FE checkpoints.

    ``shift`` (optional) turns ``f(x)`` into ``f(x - shift)`` (a location-shifted instance).
    """

    def __init__(self, benchmark: Benchmark, dim: int, max_fes: int, shift: Optional[np.ndarray] = None):
        if dim < 2 or max_fes < 1:
            raise ValueError("dim must be >= 2 and max_fes >= 1")
        if shift is not None and not benchmark.shift_safe:
            raise ValueError(f"{benchmark.key} cannot be location-shifted")
        self.benchmark, self.dim, self.max_fes = benchmark, dim, max_fes
        self.shift = None if shift is None else np.asarray(shift, dtype=float)
        self.lower = np.full(dim, float(benchmark.lower))
        self.upper = np.full(dim, float(benchmark.upper))
        self.f_opt = benchmark.optimum_f(dim)
        self.fes = 0
        self.best_f, self.best_x = np.inf, None
        self.trace: List[Tuple[int, float]] = []
        self._checkpoints = fe_checkpoints(max_fes)
        self._next_cp = 0

    @property
    def remaining(self) -> int:
        """Function evaluations left in the budget."""
        return self.max_fes - self.fes

    @property
    def best_error(self) -> float:
        """|best f − f*| of the best point evaluated so far."""
        return abs(self.best_f - self.f_opt)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the rows of ``X`` (shape (m, dim)); counts m FEs.

        +inf is a valid value: the true value exceeds the float64 range (e.g. the product term of
        Schwefel 2.22 at 1000D); it ranks worst, as in IEEE/MATLAB arithmetic. NaN is an error.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"expected shape (m, {self.dim}), got {X.shape}")
        m = X.shape[0]
        if m > self.remaining:
            raise BudgetExhausted(f"requested {m} FEs, only {self.remaining} left")
        if np.any(X < self.lower) or np.any(X > self.upper):
            raise ValueError("candidate outside the search domain")
        with np.errstate(over="ignore"):
            F = np.asarray(self.benchmark.func(X if self.shift is None else X - self.shift), dtype=float)
        if np.any(np.isnan(F)) or np.any(F == -np.inf):
            raise FloatingPointError("objective returned NaN or -inf")
        if F.min() < self.f_opt - 1e-9 * max(1.0, abs(self.f_opt)):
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


# ----------------------------------------------------------------------------------------------
# Operators
# ----------------------------------------------------------------------------------------------

def repair_out_of_bounds(X: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """Redraw every infeasible coordinate uniformly inside the domain (in place; returns X).
    Liang & Cuevas 2016, Sec. 3.3.2: infeasible solutions are discarded and regenerated."""
    bad = (X < lower) | (X > upper)
    if bad.any():
        rows, cols = np.nonzero(bad)
        X[rows, cols] = rng.uniform(lower[cols], upper[cols])
    return X


def antivirus(F_sorted: np.ndarray, n_strong: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    """Population maintenance, Eq. (3-1) and Sec. 3.3.3.2.

    ``F_sorted`` is sorted ascending (best first); its first ``n_strong`` entries are the strong
    viruses, which are never killed. ``amount ~ U{0, ..., m - n_strong}`` common viruses are
    killed: the common viruses with a value >= the population mean first, worst first; if they are
    not enough, the rest at random among the better common viruses.

    Returns ``(keep_mask, amount)``.
    """
    m = F_sorted.shape[0]
    s = min(n_strong, m)
    keep = np.ones(m, dtype=bool)
    amount = int(rng.integers(0, m - s, endpoint=True))
    if amount == 0:
        return keep, 0
    common = np.arange(s, m)
    worse_mask = F_sorted[common] >= F_sorted.mean()
    worse, better = common[worse_mask], common[~worse_mask]
    if worse.size >= amount:
        kill = worse[worse.size - amount:]  # the worst ones (F is sorted ascending)
    else:
        kill = np.concatenate([worse, rng.choice(better, amount - worse.size, replace=False)])
    keep[kill] = False
    return keep, amount


# ----------------------------------------------------------------------------------------------
# Algorithm
# ----------------------------------------------------------------------------------------------

class VOA:
    """The original continuous VOA: one run at a time, NumPy, float64."""

    name = "VOA"

    def __init__(self, config: VOAConfig = VOAConfig()):
        self.config = config

    def run(self, problem: Problem, rng: np.random.Generator) -> RunResult:
        """One run of VOA on ``problem`` until its FE budget is spent; all randomness comes from ``rng``."""
        c, n = self.config, problem.dim
        lo, hi = problem.lower, problem.upper

        X = rng.uniform(lo, hi, (min(c.n_initial, problem.remaining), n))
        F = problem.evaluate(X)
        order = np.argsort(F, kind="stable")
        X, F = X[order], F[order]

        intensity, prev_mean, iterations = 1, np.inf, 0
        history: List[Tuple[int, int, int]] = []
        while problem.remaining > 0:
            iterations += 1
            # 1-2. classify and replicate (strong children first, each parent's children together)
            s = min(c.n_strong, len(F))
            parents = np.vstack([np.repeat(X[:s], c.growth_rate_strong, axis=0),
                                 np.repeat(X[s:], c.growth_rate_common, axis=0)])
            scale = np.ones((len(parents), 1))
            scale[: s * c.growth_rate_strong] = 1.0 / intensity
            sign = rng.choice((-1.0, 1.0), parents.shape)
            children = parents + scale * (sign * rng.random(parents.shape)) * parents
            children = children[: problem.remaining]  # the last replication is cut to the budget
            # 3-4. repair, evaluate, pool, rank
            repair_out_of_bounds(children, lo, hi, rng)
            X = np.vstack([X, children])
            F = np.concatenate([F, problem.evaluate(children)])
            order = np.argsort(F, kind="stable")
            X, F = X[order], F[order]
            # 5. exploitation: intensity + 1 when the mean of the pool did not improve
            mean = F.mean()
            if not mean < prev_mean:
                intensity += 1
            prev_mean = mean
            # 6. antivirus
            keep, _ = antivirus(F, s, rng)
            X, F = X[keep], F[keep]
            # 7. population cap
            if len(F) > c.max_population:
                X, F = X[: c.n_initial], F[: c.n_initial]
            history.append((problem.fes, len(F), intensity))

        return RunResult(best_x=problem.best_x, best_f=problem.best_f, best_error=problem.best_error,
                         fes=problem.fes, iterations=iterations, trace=problem.trace,
                         history=_downsample(history), config=asdict(c))


def _downsample(rows: list, max_points: int = 200) -> list:
    if len(rows) <= max_points:
        return rows
    idx = np.unique(np.linspace(0, len(rows) - 1, max_points).astype(int))
    return [rows[i] for i in idx]
