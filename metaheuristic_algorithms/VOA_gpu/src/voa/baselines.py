"""Fixed-population baselines: GA, PSO, DE and ABC, reference implementations (NumPy, one run).

They are the algorithms VOA was compared with in its original publication (Liang & Cuevas 2016),
in their standard textbook form and settings. In this package they are **speed baselines**: their
batched versions (``voa.baselines_gpu``) show how much a fixed-size, element-wise algorithm gains
on a GPU, the easy case against which VOA-GPU (dynamic population) is measured. Every algorithm is
written in its synchronous (generational) form, the usual form on parallel hardware: all
candidates of an iteration are generated from the same population, then evaluated together.
The batched version of each follows the same specification, given here once:

* **GA**, real-coded (Deb & Agrawal 1995; Deb 2001): population 100; binary tournament selection;
  simulated binary crossover (SBX, η_c = 20) with probability 0.9 per pair and 0.5 per variable;
  polynomial mutation (η_m = 20) with probability 1/n per variable; offspring are clipped to the box;
  generational replacement with elitism (the best parent replaces the worst offspring if better).
* **PSO**, global best with constriction coefficients (Clerc & Kennedy 2002): 40 particles,
  w = 0.7298, c1 = c2 = 1.49618, initial velocity 0, velocity clamped to ±0.2 (u − ℓ); a coordinate
  that leaves the box is clipped and its velocity set to 0; personal and global bests are updated
  after the whole swarm is evaluated.
* **DE/rand/1/bin** (Storn & Price 1997): population 100, F = 0.5, CR = 0.9; r1, r2, r3 distinct
  and different from i; infeasible coordinates are redrawn uniformly in the box (as in VOA); the
  trial replaces its target if it is not worse.
* **ABC** (Karaboga & Basturk 2007): 50 food sources, limit = 50·n. Employed phase: every source i
  tries ``x_ij + φ (x_ij − x_kj)``, φ ~ U(−1, 1), for one random j and a random k ≠ i (clipped
  to the box), kept if strictly better. Onlooker phase: 50 onlookers choose sources with probability
  ∝ fitness (``1/(1+f)`` for f ≥ 0, ``1 + |f|`` otherwise) and try the same move; when several
  onlookers try one source, their best attempt competes with it. A source's trial counter is reset
  when it improves and otherwise grows by the number of attempts on it. Scout phase: the source with the most trials, if above the limit, is replaced by a
  uniformly random point (1 evaluation).

All runs stop exactly at the budget: the last iteration evaluates only the remaining FEs (the first
candidates in index order); unevaluated candidates count as +inf.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np

from .cpu import Problem
from .result import RunResult


@dataclass(frozen=True)
class GAConfig:
    """Real-coded generational GA: binary tournament, SBX crossover, polynomial mutation, elitism."""
    pop_size: int = 100
    crossover_prob: float = 0.9
    eta_c: float = 20.0
    eta_m: float = 20.0          # mutation probability per variable: 1/n


@dataclass(frozen=True)
class PSOConfig:
    """Global-best PSO with Clerc's constriction coefficients and a velocity clamp."""
    swarm_size: int = 40
    w: float = 0.7298
    c1: float = 1.49618
    c2: float = 1.49618
    vmax_fraction: float = 0.2   # velocity clamp: vmax_fraction · (u − ℓ)


@dataclass(frozen=True)
class DEConfig:
    """DE/rand/1/bin with fixed scale factor F and crossover rate CR."""
    pop_size: int = 100
    F: float = 0.5
    CR: float = 0.9


@dataclass(frozen=True)
class ABCConfig:
    """Artificial bee colony: SN food sources, employed and onlooker phases, one scout per cycle."""
    n_sources: int = 50
    limit_factor: int = 50       # limit = limit_factor · n (Karaboga & Basturk: SN · D)


# ---- shared operators (the batched versions transcribe these, element for element) -------------

def sbx_beta(u: np.ndarray, eta: float) -> np.ndarray:
    """Spread factor of SBX from U(0,1) draws ``u``."""
    return np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta + 1.0)), (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)))


def poly_delta(u: np.ndarray, eta: float) -> np.ndarray:
    """Perturbation of polynomial mutation from U(0,1) draws ``u`` (in units of u − ℓ)."""
    return np.where(u < 0.5, (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0, 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0)))


def distinct_indices(rng: np.random.Generator, N: int, i: np.ndarray, k: int) -> np.ndarray:
    """``k`` indices per row, uniform over the distinct values of ``0..N-1`` different from ``i``.

    The j-th index is uniform over N − 1 − j values; it is shifted past the already excluded values
    (``i`` and the earlier draws) in increasing order, which gives each distinct tuple equal
    probability."""
    out = np.empty((len(i), k), dtype=np.int64)
    excluded = [i.copy()]
    for j in range(k):
        r = rng.integers(0, N - 1 - j, len(i))
        for e in np.sort(np.stack(excluded, 1), axis=1).T:
            r = r + (r >= e)
        out[:, j] = r
        excluded.append(r)
    return out


def abc_fitness(F: np.ndarray) -> np.ndarray:
    """ABC's fitness of objective values F: 1 / (1 + F) for F >= 0, 1 + |F| otherwise."""
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(F >= 0, 1.0 / (1.0 + F), 1.0 + np.abs(F))


def first_per_group(target: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Mask of the best attempt (smallest F, then lowest index) for each target value."""
    order = np.argsort(F, kind="stable")
    order = order[np.argsort(target[order], kind="stable")]
    first = np.ones(len(order), dtype=bool)
    first[1:] = target[order][1:] != target[order][:-1]
    mask = np.zeros(len(order), dtype=bool)
    mask[order[first]] = True
    return mask


def _evaluate(problem: Problem, X: np.ndarray) -> np.ndarray:
    """Evaluate the first ``min(len(X), remaining)`` rows; the others get +inf."""
    v = min(len(X), problem.remaining)
    F = np.full(len(X), np.inf)
    if v > 0:
        F[:v] = problem.evaluate(X[:v])
    return F


def _result(problem: Problem, iterations: int, pop: int, config) -> RunResult:
    return RunResult(best_x=problem.best_x, best_f=problem.best_f, best_error=problem.best_error,
                     fes=problem.fes, iterations=iterations, trace=problem.trace,
                     history=[(problem.fes, pop, 0)], config=asdict(config))


# ---- algorithms -------------------------------------------------------------------------------

class GA:
    """Real-coded generational GA (see the module docstring), one run."""

    def __init__(self, config: GAConfig = GAConfig()):
        self.config = config

    def run(self, problem: Problem, rng: np.random.Generator) -> RunResult:
        """One run until the FE budget is spent; all randomness comes from ``rng``."""
        c, n, lo, hi = self.config, problem.dim, problem.lower, problem.upper
        N, span, it = c.pop_size, hi - lo, 0
        X = rng.uniform(lo, hi, (N, n))
        F = _evaluate(problem, X)
        while problem.remaining > 0:
            it += 1
            # binary tournaments: N parents, the better of two uniform picks (ties: the first)
            a, b = rng.integers(0, N, N), rng.integers(0, N, N)
            P = X[np.where(F[b] < F[a], b, a)]
            p1, p2 = P[0::2], P[1::2]
            beta = sbx_beta(rng.random(p1.shape), c.eta_c)
            cross = (rng.random((len(p1), 1)) < c.crossover_prob) & (rng.random(p1.shape) < 0.5)
            c1 = np.where(cross, 0.5 * ((1 + beta) * p1 + (1 - beta) * p2), p1)
            c2 = np.where(cross, 0.5 * ((1 - beta) * p1 + (1 + beta) * p2), p2)
            O = np.empty_like(X)
            O[0::2], O[1::2] = c1, c2
            mut = rng.random(O.shape) < 1.0 / n
            O = np.where(mut, O + poly_delta(rng.random(O.shape), c.eta_m) * span, O)
            O = np.clip(O, lo, hi)
            FO = _evaluate(problem, O)
            best, worst = int(np.argmin(F)), int(np.argmax(FO))
            if F[best] < FO[worst]:
                O[worst], FO[worst] = X[best], F[best]
            X, F = O, FO
        return _result(problem, it, N, c)


class PSO:
    """Global-best PSO with constriction coefficients (see the module docstring), one run."""

    def __init__(self, config: PSOConfig = PSOConfig()):
        self.config = config

    def run(self, problem: Problem, rng: np.random.Generator) -> RunResult:
        """One run until the FE budget is spent; all randomness comes from ``rng``."""
        c, n, lo, hi = self.config, problem.dim, problem.lower, problem.upper
        N, vmax, it = c.swarm_size, c.vmax_fraction * (hi - lo), 0
        X = rng.uniform(lo, hi, (N, n))
        V = np.zeros((N, n))
        F = _evaluate(problem, X)
        PB, PF = X.copy(), F.copy()
        g = int(np.argmin(PF))
        while problem.remaining > 0:
            it += 1
            r1, r2 = rng.random((N, n)), rng.random((N, n))
            V = np.clip(c.w * V + c.c1 * r1 * (PB - X) + c.c2 * r2 * (PB[g] - X), -vmax, vmax)
            X = X + V
            out = (X < lo) | (X > hi)
            X, V = np.clip(X, lo, hi), np.where(out, 0.0, V)
            F = _evaluate(problem, X)
            better = F < PF
            PB[better], PF[better] = X[better], F[better]
            g = int(np.argmin(PF))
        return _result(problem, it, N, c)


class DE:
    """DE/rand/1/bin (see the module docstring), one run."""

    def __init__(self, config: DEConfig = DEConfig()):
        self.config = config

    def run(self, problem: Problem, rng: np.random.Generator) -> RunResult:
        """One run until the FE budget is spent; all randomness comes from ``rng``."""
        c, n, lo, hi = self.config, problem.dim, problem.lower, problem.upper
        N, it = c.pop_size, 0
        X = rng.uniform(lo, hi, (N, n))
        F = _evaluate(problem, X)
        rows = np.arange(N)
        while problem.remaining > 0:
            it += 1
            r = distinct_indices(rng, N, rows, 3)
            M = X[r[:, 0]] + c.F * (X[r[:, 1]] - X[r[:, 2]])
            jrand = rng.integers(0, n, N)
            take = (rng.random((N, n)) < c.CR) | (np.arange(n) == jrand[:, None])
            T = np.where(take, M, X)
            bad = (T < lo) | (T > hi)
            T = np.where(bad, rng.uniform(lo, hi, (N, n)), T)
            FT = _evaluate(problem, T)
            keep = FT <= F
            X[keep], F[keep] = T[keep], FT[keep]
        return _result(problem, it, N, c)


class ABC:
    """Artificial bee colony, synchronous phases (see the module docstring), one run."""

    def __init__(self, config: ABCConfig = ABCConfig()):
        self.config = config

    def _move(self, rng, X, src, n, lo, hi):
        """Candidates ``x_src + φ (x_src − x_k)`` on one random coordinate, k ≠ src."""
        m = len(src)
        k = distinct_indices(rng, len(X), src, 1)[:, 0]
        j = rng.integers(0, n, m)
        phi = rng.uniform(-1.0, 1.0, m)
        C = X[src].copy()
        C[np.arange(m), j] = np.clip(C[np.arange(m), j] + phi * (C[np.arange(m), j] - X[k, j]), lo[j], hi[j])
        return C

    def run(self, problem: Problem, rng: np.random.Generator) -> RunResult:
        """One run until the FE budget is spent; all randomness comes from ``rng``."""
        c, n, lo, hi = self.config, problem.dim, problem.lower, problem.upper
        SN, limit, it = c.n_sources, c.limit_factor * n, 0
        X = rng.uniform(lo, hi, (SN, n))
        F = _evaluate(problem, X)
        trial = np.zeros(SN, dtype=np.int64)
        src = np.arange(SN)
        while problem.remaining > 0:
            it += 1
            # employed bees
            C = self._move(rng, X, src, n, lo, hi)
            FC = _evaluate(problem, C)
            ok = FC < F
            X[ok], F[ok] = C[ok], FC[ok]
            trial = np.where(ok, 0, trial + 1)
            # onlooker bees
            fit = abc_fitness(F)
            p = fit / fit.sum() if fit.sum() > 0 else np.full(SN, 1.0 / SN)
            tgt = np.minimum(np.searchsorted(np.cumsum(p), rng.random(SN) * p.sum(), side="right"), SN - 1)
            C = self._move(rng, X, tgt, n, lo, hi)
            FC = _evaluate(problem, C)
            best = first_per_group(tgt, FC)
            win = best & (FC < F[tgt])
            X[tgt[win]], F[tgt[win]] = C[win], FC[win]
            improved = np.bincount(tgt[win], minlength=SN) > 0
            trial = np.where(improved, 0, trial + np.bincount(tgt, minlength=SN))
            # scout bee
            s = int(np.argmax(trial))
            if trial[s] > limit and problem.remaining > 0:
                X[s] = rng.uniform(lo, hi)
                F[s] = _evaluate(problem, X[s:s + 1])[0]
                trial[s] = 0
        return _result(problem, it, SN, c)


BASELINES: Dict[str, type] = {"GA": GA, "PSO": PSO, "DE": DE, "ABC": ABC}
