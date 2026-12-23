"""Batched, GPU-resident Virus Optimization Algorithm (continuous VOA, Dissertation Chapter 3).

This is the same algorithm as the original VOA on the CPU: class ``VOA`` in
``VOA_SelfAdaptive/src/savoa/voa.py`` (the original VOA, not SaVOA; it only lives in that package),
restructured for a GPU:

* ``R`` independent runs are advanced together. The population of every run is a slice of one
  tensor ``X`` of shape (R, W, n), sorted best-first. Populations differ in size between runs (the
  antivirus kills a random number of viruses), so each run has a count ``P[r]``, and the slots beyond
  it are padding with objective value +inf.
* Every step of one replication (classification, replication, repair, evaluation, pooling, ranking,
  intensity update, antivirus, population cap) is a data-parallel tensor operation over all runs,
  all viruses and all coordinates at once. There is no Python loop over runs or viruses.
* Each step does the same thing as the reference, step by step: see docs/DESIGN.md, Sec. 2, for
  the mapping and for the points where the random numbers are drawn differently while keeping the
  same distribution.

Use :func:`optimize` for one-liners and :class:`BatchedVOA` for experiments.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .benchmarks import BatchObjective, Benchmark, get_benchmark
from .device import Timer, free_memory_bytes, resolve_device, resolve_dtype

INF = float("inf")
# Padding slots hold NaN, which sorts after every number, +inf included: +inf is a legitimate
# objective value (overflow of the true value, e.g. Schwefel 2.22 at 1000D) and ranks worst.
PAD = float("nan")


@dataclass(frozen=True)
class VOAConfig:
    """Identical fields and defaults to ``savoa.VOAConfig`` (checked by the tests)."""

    n_initial: int = 50
    n_strong: int = 10
    growth_rate_strong: int = 8
    growth_rate_common: int = 2
    max_population: int = 1000

    def __post_init__(self) -> None:
        if min(self.n_initial, self.n_strong, self.growth_rate_strong, self.growth_rate_common) < 1:
            raise ValueError("all VOA parameters must be >= 1")
        if self.max_population < self.n_initial:
            raise ValueError("max_population must be >= n_initial")


@dataclass
class BatchProblem:
    """``n_runs`` independent instances of one benchmark, each with its own FE budget.

    ``shifts`` (optional, shape (n_runs, dim)) gives every run its own location shift ``f(x - o)``.
    """

    benchmark: Benchmark
    dim: int
    max_fes: int
    n_runs: int = 1
    shifts: Optional[np.ndarray] = None
    n_checkpoints: int = 60

    def __post_init__(self) -> None:
        if isinstance(self.benchmark, str):
            self.benchmark = get_benchmark(self.benchmark)
        if self.dim < 2:
            raise ValueError("dim must be >= 2")
        if self.max_fes < 1 or self.n_runs < 1:
            raise ValueError("max_fes and n_runs must be >= 1")
        if self.shifts is not None:
            self.shifts = np.asarray(self.shifts, dtype=float)
            if self.shifts.shape != (self.n_runs, self.dim):
                raise ValueError(f"shifts must have shape {(self.n_runs, self.dim)}, got {self.shifts.shape}")

    @property
    def f_opt(self) -> float:
        return self.benchmark.optimum_f(self.dim)

    def checkpoints(self) -> List[int]:
        """The same log-spaced FE checkpoints as ``savoa.Problem``."""
        cps = np.unique(np.geomspace(1, self.max_fes, self.n_checkpoints).astype(np.int64))
        return sorted(set(int(c) for c in cps) | {int(self.max_fes)})


@dataclass
class RunResult:
    run: int
    best_x: np.ndarray
    best_f: float
    best_error: float
    fes: int
    iterations: int
    trace: List[Tuple[int, float]] = field(default_factory=list)  # (FEs, best error)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchResult:
    algorithm: str
    benchmark: str
    dim: int
    max_fes: int
    device: str
    dtype: str
    seed: int
    seconds: float  # wall-clock time of the whole batch, device work included
    runs: List[RunResult]

    @property
    def best_errors(self) -> np.ndarray:
        return np.array([r.best_error for r in self.runs])


# --------------------------------------------------------------------------------------------
# Operators (pure functions on tensors; unit-tested against the reference semantics)
# --------------------------------------------------------------------------------------------

def child_parent_index(P: torch.Tensor, n_strong: int, gs: int, gc: int, n_children: torch.Tensor,
                       width: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Which parent each child slot comes from, for every run.

    Child ``k`` of run ``r`` corresponds to row ``k`` of the reference's
    ``vstack([repeat(X[:s], gs), repeat(X[s:], gc)])`` (strong children first, each parent's
    children contiguous), truncated to ``n_children[r]`` (the remaining FE budget).

    Returns ``(parent, is_strong, valid)``, each of shape (R, width).
    """
    s = P.clamp(max=n_strong)
    n_sc = (s * gs).unsqueeze(1)
    k = torch.arange(width, device=P.device).unsqueeze(0)
    is_strong = k < n_sc
    parent = torch.where(is_strong, k // gs, s.unsqueeze(1) + (k - n_sc) // gc)
    valid = k < n_children.unsqueeze(1)
    return torch.where(valid, parent, torch.zeros_like(parent)), is_strong, valid


def antivirus_keep(F_sorted: torch.Tensor, mean: torch.Tensor, m: torch.Tensor, s: torch.Tensor,
                   amount: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Population maintenance (Eq. 3-1, Sec. 3.3.3.2), batched. Same rule as ``savoa.operators.antivirus``.

    For run ``r``: the first ``m[r]`` entries of ``F_sorted[r]`` are the pooled population, sorted
    ascending; the first ``s[r]`` are strong and are never killed. ``amount[r]`` common viruses are
    killed: first the common viruses with value >= ``mean[r]``, worst first; if they are not enough,
    the rest are chosen uniformly at random, without replacement, among the better common viruses.
    The random choice takes the ``extra`` better viruses with the smallest ``keys`` (U(0,1) each),
    which is a uniform sample without replacement.

    Returns the boolean keep mask (R, M); slots ``>= m[r]`` are never kept.
    """
    M = F_sorted.shape[1]
    pos = torch.arange(M, device=F_sorted.device).unsqueeze(0)
    m_, s_ = m.unsqueeze(1), s.unsqueeze(1)
    in_pool = pos < m_
    common = (pos >= s_) & in_pool
    worse = common & (F_sorted >= mean.unsqueeze(1))  # a suffix of [s, m) because F is sorted
    n_worse = worse.sum(1)
    n_tail = torch.minimum(amount, n_worse).unsqueeze(1)
    kill = (pos >= m_ - n_tail) & in_pool  # the n_tail worst viruses
    better = common & ~worse
    extra = (amount - n_worse).clamp(min=0).unsqueeze(1)
    rank = torch.where(better, keys, torch.full_like(keys, 2.0)).argsort(1).argsort(1)
    kill |= better & (rank < extra)
    return in_pool & ~kill


def checkpoint_crossings(cps: torch.Tensor, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """(R, K) mask of the checkpoints passed when the FE count went from ``before`` to ``after``."""
    return (cps.unsqueeze(0) > before.unsqueeze(1)) & (cps.unsqueeze(0) <= after.unsqueeze(1))


def estimate_bytes_per_run(config: VOAConfig, dim: int, dtype: torch.dtype) -> int:
    """Upper bound of the device memory one run needs at its widest replication."""
    widest = config.max_population * (1 + max(config.growth_rate_strong, config.growth_rate_common))
    item = torch.tensor([], dtype=dtype).element_size()
    return int(widest * (dim * item * 6 + 64))  # ~6 (pool x n) buffers + per-slot bookkeeping


def suggest_batch_runs(config: VOAConfig, dim: int, dtype: torch.dtype, device: torch.device,
                       wanted: int, memory_fraction: float = 0.6) -> int:
    """Largest batch <= ``wanted`` that fits in ``memory_fraction`` of the free device memory."""
    free = free_memory_bytes(device)
    if free is None:
        return wanted
    return max(1, min(wanted, int(free * memory_fraction) // estimate_bytes_per_run(config, dim, dtype)))


# --------------------------------------------------------------------------------------------
# The algorithm
# --------------------------------------------------------------------------------------------

def _round_up(x: int, multiple: int) -> int:
    return -(-x // multiple) * multiple


class BatchedVOA:
    name = "VOA-GPU"

    def __init__(self, config: VOAConfig = VOAConfig(), chunk_elements: int = 1 << 26,
                 width_multiple: int = 1):
        """``width_multiple`` rounds the padded population and offspring widths up to a multiple of
        this number, so the kernels see few distinct tensor shapes. It changes nothing in the
        algorithm (padding slots are masked out). Use > 1 on backends that compile one kernel per
        shape (MPS) or with ``torch.compile``/CUDA graphs; eager CUDA and CPU do not need it."""
        if width_multiple < 1:
            raise ValueError("width_multiple must be >= 1")
        self.config = config
        self.chunk_elements = chunk_elements
        self.width_multiple = width_multiple

    def run(self, problem: BatchProblem, seed: int, device: Union[str, torch.device] = "auto",
            dtype: Union[str, torch.dtype] = "float64") -> BatchResult:
        dev = resolve_device(device) if isinstance(device, str) else device
        dt = resolve_dtype(dtype, dev) if isinstance(dtype, str) else dtype
        with torch.no_grad(), Timer(dev) as timer:
            out = self._run(problem, seed, dev, dt)
        out.seconds = timer.seconds
        return out

    def _run(self, problem: BatchProblem, seed: int, dev: torch.device, dt: torch.dtype) -> BatchResult:
        c = self.config
        R, n, gs, gc = problem.n_runs, problem.dim, c.growth_rate_strong, c.growth_rate_common
        bench = problem.benchmark
        lo, hi = float(bench.lower), float(bench.upper)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        i64 = dict(device=dev, dtype=torch.int64)
        fl = dict(device=dev, dtype=dt)

        def rand(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=gen, **fl)

        shifts = None if problem.shifts is None else torch.as_tensor(problem.shifts)
        objective = BatchObjective(bench, n, dev, dt, shifts, self.chunk_elements)
        runs = torch.arange(R, **i64)
        cps = torch.tensor(problem.checkpoints(), **i64)
        K = cps.numel()
        trace_f = torch.full((R, K), INF, **fl)
        trace_fes = torch.zeros((R, K), **i64)
        trace_pop = torch.zeros((R, K), **i64)
        trace_int = torch.zeros((R, K), **i64)
        nonfinite = torch.zeros((), device=dev, dtype=torch.bool)

        # ---- initial population: uniform in the domain, evaluated, ranked ----------------------
        n0 = min(c.n_initial, problem.max_fes)
        X = rand(R, n0, n).mul_(hi - lo).add_(lo)
        F = objective.evaluate(X.reshape(R * n0, n), runs.repeat_interleave(n0)).view(R, n0)
        nonfinite |= (torch.isnan(F) | (F == -INF)).any()
        fes = torch.full((R,), n0, **i64)
        best_f, arg = F.min(1)
        best_x = X[runs, arg].clone()
        crossed = checkpoint_crossings(cps, torch.zeros_like(fes), fes)
        trace_f = torch.where(crossed, best_f.unsqueeze(1), trace_f)
        trace_fes = torch.where(crossed, fes.unsqueeze(1), trace_fes)
        order = F.argsort(dim=1, stable=True)
        F = F.gather(1, order)
        X = X.gather(1, order.unsqueeze(-1).expand(R, n0, n))
        P = torch.full((R,), n0, **i64)
        intensity = torch.ones(R, **i64)
        prev_avg = torch.full((R,), INF, **fl)
        iterations = torch.zeros(R, **i64)

        def plan(P: torch.Tensor, fes: torch.Tensor):
            """Strong-virus count and number of children of the next replication of every run
            (0 for runs whose budget is spent; the last replication is cut to the budget)."""
            remaining = problem.max_fes - fes
            s = P.clamp(max=c.n_strong)
            n_children = torch.minimum(s * gs + (P - s) * gc, remaining).clamp(min=0)
            return remaining > 0, s, n_children

        active, s, n_children = plan(P, fes)
        C, N = torch.stack([n_children.max(), n_children.sum()]).tolist()
        # One device->host synchronisation per replication: the sizes of the next tensors.
        while C > 0:
            C = _round_up(C, self.width_multiple)
            W = X.shape[1]

            # ---- replication, Eq. (3-2)/(3-3): child = v +/- U(0,1)/intensity * v (strong) ----
            parent, is_strong, valid = child_parent_index(P, c.n_strong, gs, gc, n_children, C)
            kids = X.gather(1, parent.unsqueeze(-1).expand(R, C, n))
            scale = torch.where(is_strong, 1.0 / intensity.unsqueeze(1).to(dt),
                                torch.ones((), **fl)).unsqueeze(-1)
            # 1 + scale*U, U = 1 - 2r in (-1, 1]: same law as sign*U(0,1), and like the reference it
            # never gives the factor 0 exactly (2r - 1 would, with prob. 2^-24 per coordinate in float32)
            noise = rand(R, C, n).mul_(-2.0).add_(1.0).mul_(scale).add_(1.0)
            kids.mul_(noise)
            del noise
            # ---- infeasible coordinates are regenerated uniformly in the domain ---------------
            fresh = rand(R, C, n).mul_(hi - lo).add_(lo)
            kids = torch.where((kids < lo) | (kids > hi), fresh, kids)
            del fresh

            # ---- evaluation of the valid children only (a prefix of every row) ---------------
            if N == R * C:
                Fc = objective.evaluate(kids.reshape(R * C, n), runs.repeat_interleave(C)).view(R, C)
            else:
                ends = n_children.cumsum(0)
                flat = torch.arange(N, device=dev)
                rr = torch.searchsorted(ends, flat, right=True)
                cc = flat - (ends - n_children)[rr]
                Fc = torch.full((R, C), PAD, **fl)
                Fc[rr, cc] = objective.evaluate(kids[rr, cc], rr)
            nonfinite |= (valid & (torch.isnan(Fc) | (Fc == -INF))).any()
            fes_before, fes = fes, fes + n_children
            mn, arg = torch.where(valid, Fc, torch.full((), INF, **fl)).min(1)
            improved = mn < best_f
            best_f = torch.where(improved, mn, best_f)
            best_x = torch.where(improved.unsqueeze(1), kids[runs, arg], best_x)

            # ---- pool predecessors + children, rank (stable: predecessors first on ties) ------
            XP = torch.cat([X, kids], 1)
            del kids
            FP = torch.cat([F, Fc], 1)
            order = FP.argsort(dim=1, stable=True)
            FS = FP.gather(1, order)
            m = P + n_children
            in_pool = torch.arange(W + C, device=dev).unsqueeze(0) < m.unsqueeze(1)
            avg = torch.where(in_pool, FS, torch.zeros((), **fl)).sum(1) / m.to(dt)

            # ---- exploitation update (Sec. 3.3.3.1): intensity + 1 when the average did not improve
            intensity = intensity + (active & ~(avg < prev_avg)).long()
            prev_avg = torch.where(active, avg, prev_avg)

            # ---- antivirus, Eq. (3-1): amount ~ U{0, ..., m - s} ----------------------------
            span = (m - s + 1).to(dt)
            amount = torch.minimum((rand(R) * span).long(), m - s)
            amount = torch.where(active, amount, torch.zeros_like(amount))
            keep = antivirus_keep(FS, avg, m, s, amount, rand(R, W + C))
            P_new = keep.sum(1)
            # ---- population cap (Sec. 3.3.3.2): above max_population keep the best n_initial
            P_new = torch.where(P_new > c.max_population, torch.full_like(P_new, c.n_initial), P_new)
            iterations += active.long()

            active, s, n_children = plan(P_new, fes)
            W_new, C, N, bad = torch.stack(
                [P_new.max(), n_children.max(), n_children.sum(), nonfinite.long()]).tolist()
            if bad:
                raise FloatingPointError(f"{bench.key}: the objective returned NaN or -inf")

            # ---- compact survivors (order preserved) with one gather of the pool --------------
            W_new = min(_round_up(W_new, self.width_multiple), FP.shape[1])
            compact = (~keep).to(torch.uint8).argsort(dim=1, stable=True)
            final = order.gather(1, compact[:, :W_new])
            X = XP.gather(1, final.unsqueeze(-1).expand(R, W_new, n))
            F = FP.gather(1, final)
            F = torch.where(torch.arange(W_new, device=dev).unsqueeze(0) < P_new.unsqueeze(1), F,
                            torch.full((), PAD, **fl))
            P = P_new

            crossed = checkpoint_crossings(cps, fes_before, fes)
            trace_f = torch.where(crossed, best_f.unsqueeze(1), trace_f)
            trace_fes = torch.where(crossed, fes.unsqueeze(1), trace_fes)
            trace_pop = torch.where(crossed, P.unsqueeze(1), trace_pop)
            trace_int = torch.where(crossed, intensity.unsqueeze(1), trace_int)

        return self._collect(problem, seed, dev, dt, best_f, best_x, fes, iterations, P,
                             trace_f, trace_fes, trace_pop, trace_int, cps)

    def _collect(self, problem, seed, dev, dt, best_f, best_x, fes, iterations, P,
                 trace_f, trace_fes, trace_pop, trace_int, cps) -> BatchResult:
        f_opt = problem.f_opt
        best_f = best_f.cpu().double().numpy()
        best_x = best_x.cpu().double().numpy()
        fes, iterations, P = (t.cpu().numpy() for t in (fes, iterations, P))
        tf, tfe, tp, ti = (t.cpu().numpy() for t in (trace_f.cpu().double(), trace_fes, trace_pop, trace_int))
        eps = torch.finfo(dt).eps
        tol = math.sqrt(eps) * max(1.0, abs(f_opt))
        results = []
        for r in range(problem.n_runs):
            if best_f[r] < f_opt - tol:
                raise AssertionError(f"run {r}: value {best_f[r]!r} below the known optimum {f_opt!r}: "
                                     "the benchmark definition or shift is inconsistent")
            hit = tfe[r] > 0
            results.append(RunResult(
                run=r, best_x=best_x[r], best_f=float(best_f[r]), best_error=abs(float(best_f[r]) - f_opt),
                fes=int(fes[r]), iterations=int(iterations[r]),
                trace=[(int(a), abs(float(b) - f_opt)) for a, b in zip(tfe[r][hit], tf[r][hit])],
                diagnostics={"config": asdict(self.config), "final_population": int(P[r]),
                             "history(fes,pop,intensity)": [
                                 (int(a), int(b), int(c)) for a, b, c in zip(tfe[r][hit], tp[r][hit], ti[r][hit])
                                 if b > 0]},
            ))
        return BatchResult(algorithm=self.name, benchmark=problem.benchmark.key, dim=problem.dim,
                           max_fes=problem.max_fes, device=str(dev), dtype=str(dt).replace("torch.", ""),
                           seed=int(seed), seconds=float("nan"), runs=results)


def optimize(benchmark: str, dim: int, max_fes: int, seed: int, n_runs: int = 1,
             device: str = "auto", dtype: str = "float64", **config) -> BatchResult:
    """Run ``n_runs`` independent VOA runs on one benchmark at once."""
    problem = BatchProblem(get_benchmark(benchmark), dim, max_fes, n_runs)
    return BatchedVOA(VOAConfig(**config)).run(problem, seed, device, dtype)
