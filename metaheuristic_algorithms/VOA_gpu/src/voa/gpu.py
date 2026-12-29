"""VOA-GPU: the same algorithm as VOA (``voa.cpu``), batched on a PyTorch device (CUDA, CPU, MPS).

Design
------
``R`` independent runs advance together. Run ``r`` keeps its population in row ``r`` of

* ``X``: (R, W, n) positions, sorted best-first;
* ``F``: (R, W) objective values; slots beyond the run's population size ``P[r]`` are padding,
  marked NaN (NaN sorts after every number, +inf included, so +inf stays a valid worst value).

Every step of a replication is one data-parallel tensor operation over runs × viruses ×
coordinates; nothing loops over runs or viruses in Python. The host needs only the sizes of the
next tensors, fetched in one device→host transfer per replication.

Correspondence with VOA (``voa.cpu.VOA.run``), step by step:

====================  ==============================================  ===========================
step                  VOA (one run)                                   VOA-GPU (R runs)
====================  ==============================================  ===========================
classify              first ``s = min(n_strong, P)`` are strong       per-run ``s[r]``
replicate             ``v + scale·sign·U(0,1)·v``                     ``v·(1 + scale·(1 − 2U))``
budget                children cut to the remaining FEs               ``n_children[r]`` ≤ remaining
repair                redraw infeasible coordinates U(lo, hi)         same, element-wise
evaluate, pool, rank  ``vstack`` + stable argsort                     ``cat`` + row-wise stable sort
exploitation          intensity + 1 if the pool mean did not improve  same, per run
antivirus             ``antivirus(F, s, rng)``                        :func:`antivirus_keep`
population cap        > max_population → best ``n_initial``           same
====================  ==============================================  ===========================

Random numbers are drawn differently from VOA but with the same distributions:
``sign·U(0,1)`` with a fair sign is U(−1, 1) like ``1 − 2U``; the random choice without
replacement of the antivirus takes the smallest of i.i.d. U(0,1) keys.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from .benchmarks import Benchmark, get_benchmark
from .config import VOAConfig
from .device import Timer, free_memory_bytes, resolve_device, resolve_dtype
from .result import RunResult, fe_checkpoints

INF = float("inf")
PAD = float("nan")  # value of padding slots


# ----------------------------------------------------------------------------------------------
# Problem and result
# ----------------------------------------------------------------------------------------------

@dataclass
class BatchProblem:
    """``n_runs`` independent runs of one benchmark, each with the budget ``max_fes``.

    ``shifts`` (optional, shape (n_runs, dim)) gives every run its own location shift ``f(x - o)``.
    """

    benchmark: Benchmark
    dim: int
    max_fes: int
    n_runs: int = 1
    shifts: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if isinstance(self.benchmark, str):
            self.benchmark = get_benchmark(self.benchmark)
        if self.dim < 2 or self.max_fes < 1 or self.n_runs < 1:
            raise ValueError("dim must be >= 2, max_fes and n_runs >= 1")
        if self.shifts is not None:
            self.shifts = np.asarray(self.shifts, dtype=float)
            if self.shifts.shape != (self.n_runs, self.dim):
                raise ValueError(f"shifts must have shape {(self.n_runs, self.dim)}, got {self.shifts.shape}")
            if not self.benchmark.shift_safe:
                raise ValueError(f"{self.benchmark.key} cannot be location-shifted")

    @property
    def f_opt(self) -> float:
        """Optimum value f* of the benchmark in this dimension."""
        return self.benchmark.optimum_f(self.dim)


@dataclass
class BatchResult:
    """Result of one batch: one RunResult per run, plus the wall-clock time and peak device memory."""
    device: str
    dtype: str
    seed: int
    seconds: float  # wall-clock time of the whole batch, device work included
    runs: List[RunResult]
    peak_memory_bytes: Optional[int] = None  # CUDA only: peak memory held by tensors during the batch

    @property
    def best_errors(self) -> np.ndarray:
        """Final error of every run of the batch."""
        return np.array([r.best_error for r in self.runs])


# ----------------------------------------------------------------------------------------------
# Operators: pure tensor functions, unit-tested against VOA's operators
# ----------------------------------------------------------------------------------------------

def child_parent_index(P: torch.Tensor, n_strong: int, gs: int, gc: int, n_children: torch.Tensor,
                       width: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parent of every child slot, for every run.

    Child ``k`` of run ``r`` is row ``k`` of VOA's ``vstack(repeat(X[:s], gs), repeat(X[s:], gc))``:
    strong children first, the children of one parent together, cut to ``n_children[r]``.

    Returns ``(parent, is_strong, valid)``, each (R, width); invalid slots have parent 0.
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
    """The antivirus (Eq. 3-1) of every run at once; the same rule as ``voa.cpu.antivirus``.

    Row ``r``: the first ``m[r]`` entries of ``F_sorted`` are the pool, sorted ascending; the first
    ``s[r]`` are strong and survive. ``amount[r]`` common viruses die: those with a value >=
    ``mean[r]`` first, worst first; the rest uniformly at random among the better common ones,
    taken as the ones with the smallest ``keys`` (i.i.d. U(0,1)).

    Returns the keep mask (R, M); slots >= ``m[r]`` are never kept.
    """
    pos = torch.arange(F_sorted.shape[1], device=F_sorted.device).unsqueeze(0)
    m_, s_ = m.unsqueeze(1), s.unsqueeze(1)
    in_pool = pos < m_
    common = (pos >= s_) & in_pool
    worse = common & (F_sorted >= mean.unsqueeze(1))  # a suffix of [s, m): F is sorted
    n_worse = worse.sum(1)
    kill = in_pool & (pos >= m_ - torch.minimum(amount, n_worse).unsqueeze(1))  # the worst ones
    better = common & ~worse
    extra = (amount - n_worse).clamp(min=0).unsqueeze(1)
    rank = torch.where(better, keys, torch.full_like(keys, 2.0)).argsort(dim=1).argsort(dim=1)
    return in_pool & ~(kill | (better & (rank < extra)))


def estimate_bytes_per_run(config: VOAConfig, dim: int, dtype: torch.dtype) -> int:
    """Upper bound of the device memory of one run at its widest replication: about six
    (pool × n) buffers. The pool holds at most ``max_population · (1 + max growth rate)`` viruses."""
    widest = config.max_population * (1 + max(config.growth_rate_strong, config.growth_rate_common))
    return int(widest * (dim * torch.tensor([], dtype=dtype).element_size() * 6 + 64))


def suggest_batch_runs(config: VOAConfig, dim: int, dtype: torch.dtype, device: torch.device,
                       wanted: int, memory_fraction: float = 0.6) -> int:
    """The largest batch <= ``wanted`` that fits in ``memory_fraction`` of the free CUDA memory."""
    free = free_memory_bytes(device)
    if free is None:
        return wanted
    return max(1, min(wanted, int(free * memory_fraction) // estimate_bytes_per_run(config, dim, dtype)))


# ----------------------------------------------------------------------------------------------
# Objective evaluation
# ----------------------------------------------------------------------------------------------

class _Objective:
    """Evaluates rows that belong to different runs (each with its own shift), in chunks of at most
    ``chunk_elements`` scalars. Functions with ``needs_float64`` are evaluated in float64."""

    def __init__(self, problem: BatchProblem, device: torch.device, dtype: torch.dtype, chunk_elements: int):
        self.func, self.dtype = problem.benchmark.func, dtype
        self.eval_dtype = torch.float64 if problem.benchmark.needs_float64 else dtype
        if self.eval_dtype == torch.float64 and device.type == "mps":
            raise ValueError(f"{problem.benchmark.key} must be evaluated in float64, which MPS lacks")
        self.shifts = (None if problem.shifts is None
                       else torch.as_tensor(problem.shifts, device=device, dtype=self.eval_dtype))
        self.chunk_rows = max(1, chunk_elements // problem.dim)

    def __call__(self, rows: torch.Tensor, run: torch.Tensor) -> torch.Tensor:
        """``rows``: (N, n); ``run``: (N,) run index of every row. Returns (N,)."""
        out = torch.empty(rows.shape[0], device=rows.device, dtype=self.dtype)
        for a in range(0, rows.shape[0], self.chunk_rows):
            b = a + self.chunk_rows
            x = rows[a:b].to(self.eval_dtype)
            if self.shifts is not None:
                x = x - self.shifts[run[a:b]]
            out[a:b] = self.func(x).to(self.dtype)
        return out


# ----------------------------------------------------------------------------------------------
# The algorithm
# ----------------------------------------------------------------------------------------------

def _round_up(x: int, multiple: int) -> int:
    return -(-x // multiple) * multiple


class VOAGPU:
    """VOA-GPU: many independent VOA runs at once on one PyTorch device.

    Args:
        config: VOA parameters (shared by all runs of a batch).
        device: ``auto`` (cuda, then mps, then cpu), ``cuda``, ``cuda:N``, ``cpu`` or ``mps``.
        dtype: ``float64`` (the precision of VOA) or ``float32`` (speed mode).
        width_multiple: round the padded widths up to a multiple of this number, so that the
            kernels see few distinct shapes. It does not change the algorithm (padding is masked).
            Useful on MPS (one compiled kernel per shape) and with ``torch.compile``.
        chunk_elements: maximum scalars per objective-evaluation chunk (bounds the memory of the
            benchmark's temporaries).
    """

    name = "VOA-GPU"

    def __init__(self, config: VOAConfig = VOAConfig(), device: Union[str, torch.device] = "auto",
                 dtype: Union[str, torch.dtype] = "float64", width_multiple: int = 1,
                 chunk_elements: int = 1 << 26):
        if width_multiple < 1:
            raise ValueError("width_multiple must be >= 1")
        self.config = config
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.dtype = resolve_dtype(dtype, self.device) if isinstance(dtype, str) else dtype
        self.width_multiple = width_multiple
        self.chunk_elements = chunk_elements

    def run(self, problem: BatchProblem, seed: int) -> BatchResult:
        """Run ``problem.n_runs`` independent runs; the batch shares one random stream seeded by ``seed``."""
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        with torch.no_grad(), Timer(self.device) as timer:
            runs = _Batch(self, problem, seed).run()
        return BatchResult(device=str(self.device), dtype=str(self.dtype).replace("torch.", ""),
                           seed=int(seed), seconds=timer.seconds, runs=runs,
                           peak_memory_bytes=torch.cuda.max_memory_allocated(self.device) if cuda else None)


class _Batch:
    """The state of one batch of runs and the steps of a replication."""

    def __init__(self, algo: VOAGPU, problem: BatchProblem, seed: int):
        self.c, self.problem, self.wm = algo.config, problem, algo.width_multiple
        self.dev, self.dt = algo.device, algo.dtype
        self.R, self.n = problem.n_runs, problem.dim
        self.lo, self.hi = float(problem.benchmark.lower), float(problem.benchmark.upper)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))
        self.objective = _Objective(problem, self.dev, self.dt, algo.chunk_elements)
        self.runs = torch.arange(self.R, device=self.dev)
        self.invalid_value = torch.zeros((), dtype=torch.bool, device=self.dev)  # NaN or -inf seen
        # convergence trace and history at the FE checkpoints
        self.cps = torch.tensor(fe_checkpoints(problem.max_fes), device=self.dev)
        K = self.cps.numel()
        self.trace_f = self._full((self.R, K), INF)
        self.trace_fes, self.trace_pop, self.trace_int = (self._ints((self.R, K)) for _ in range(3))

    # ---- small helpers ------------------------------------------------------------------------
    def _rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=self.gen, device=self.dev, dtype=self.dt)

    def _full(self, shape, value: float) -> torch.Tensor:
        return torch.full(shape, value, device=self.dev, dtype=self.dt)

    def _ints(self, shape, value: int = 0) -> torch.Tensor:
        return torch.full(shape, value, device=self.dev, dtype=torch.int64)

    def _evaluate(self, rows: torch.Tensor, run: torch.Tensor) -> torch.Tensor:
        F = self.objective(rows, run)
        self.invalid_value |= (torch.isnan(F) | (F == -INF)).any()
        return F

    # ---- the run ------------------------------------------------------------------------------
    def run(self) -> List[RunResult]:
        """Run the batch to the end of every run's budget; one host synchronization per replication."""
        c, R, n = self.c, self.R, self.n
        # Initial population: uniform in the domain, evaluated, sorted.
        n0 = min(c.n_initial, self.problem.max_fes)
        X = self._rand(R, n0, n).mul_(self.hi - self.lo).add_(self.lo)
        F = self._evaluate(X.reshape(R * n0, n), self.runs.repeat_interleave(n0)).view(R, n0)
        self.fes = self._ints((R,), n0)
        self.best_f, arg = F.min(1)
        self.best_x = X[self.runs, arg].clone()
        order = F.argsort(dim=1, stable=True)
        self.X, self.F = X.gather(1, order.unsqueeze(-1).expand(R, n0, n)), F.gather(1, order)
        self.P = self._ints((R,), n0)
        self.intensity = self._ints((R,), 1)
        self.prev_mean = self._full((R,), INF)
        self.iterations = self._ints((R,))
        self._record(self._ints((R,)))

        n_children = self._n_children(self.P, self.fes)
        C, N, _ = self._sync(n_children)
        while C > 0:
            n_children, C, N = self._replicate_and_select(n_children, C, N)
        return self._results()

    def _n_children(self, P: torch.Tensor, fes: torch.Tensor) -> torch.Tensor:
        """Children of every run in a replication: ``s·gs + (P − s)·gc``, cut to the remaining
        budget (0 once the budget is spent)."""
        s = P.clamp(max=self.c.n_strong)
        full = s * self.c.growth_rate_strong + (P - s) * self.c.growth_rate_common
        return torch.minimum(full, self.problem.max_fes - fes).clamp(min=0)

    def _sync(self, n_children: torch.Tensor, P_new: Optional[torch.Tensor] = None) -> Tuple[int, int, int]:
        """The one device->host transfer of a replication: padded offspring width C, total
        offspring N and (when given) the largest new population. Also raises on NaN/-inf values."""
        values = [n_children.max(), n_children.sum(), self.invalid_value.long()]
        if P_new is not None:
            values.append(P_new.max())
        out = torch.stack(values).tolist()
        if out[2]:
            raise FloatingPointError(f"{self.problem.benchmark.key}: the objective returned NaN or -inf")
        return (_round_up(out[0], self.wm) if out[0] else 0), out[1], (out[3] if P_new is not None else 0)

    def _replicate_and_select(self, n_children: torch.Tensor, C: int, N: int) -> Tuple[torch.Tensor, int, int]:
        """One replication of every active run. Returns the plan of the next one."""
        c, R, n = self.c, self.R, self.n
        X, F, P = self.X, self.F, self.P
        active = n_children > 0
        s = P.clamp(max=c.n_strong)

        # Replication, Eq. (3-2)/(3-3): child = v·(1 + scale·U), U = 1 − 2r ∈ (−1, 1], scale =
        # 1/intensity for strong parents and 1 for common ones. (1 − 2r, unlike 2r − 1, never
        # yields the factor 0, which the published operator cannot produce either.)
        parent, is_strong, valid = child_parent_index(P, c.n_strong, c.growth_rate_strong,
                                                      c.growth_rate_common, n_children, C)
        kids = X.gather(1, parent.unsqueeze(-1).expand(R, C, n))
        scale = torch.where(is_strong, 1.0 / self.intensity.unsqueeze(1).to(self.dt),
                            torch.ones((), device=self.dev, dtype=self.dt)).unsqueeze(-1)
        kids.mul_(self._rand(R, C, n).mul_(-2.0).add_(1.0).mul_(scale).add_(1.0))
        # Repair: infeasible coordinates are redrawn uniformly in the domain. Written in place
        # (mask and result), so the step needs one (R, C, n) buffer besides the children, not three.
        fresh = self._rand(R, C, n).mul_(self.hi - self.lo).add_(self.lo)
        outside = kids < self.lo
        outside.logical_or_(kids > self.hi)
        torch.where(outside, fresh, kids, out=kids)
        del fresh, outside

        # Evaluation of the valid children only. They form a prefix of every row, so their
        # (run, slot) indices come from a prefix sum: no nonzero(), no extra synchronisation.
        if N == R * C:
            Fc = self._evaluate(kids.reshape(R * C, n), self.runs.repeat_interleave(C)).view(R, C)
        else:
            ends = n_children.cumsum(0)
            flat = torch.arange(N, device=self.dev)
            rr = torch.searchsorted(ends, flat, right=True)
            cc = flat - (ends - n_children)[rr]
            Fc = self._full((R, C), PAD)
            Fc[rr, cc] = self._evaluate(kids[rr, cc], rr)
        fes_before, self.fes = self.fes, self.fes + n_children
        best, arg = torch.where(valid, Fc, self._full((), INF)).min(1)
        improved = best < self.best_f
        self.best_f = torch.where(improved, best, self.best_f)
        self.best_x = torch.where(improved.unsqueeze(1), kids[self.runs, arg], self.best_x)

        # Pool parents and children and rank them (stable: parents first on ties, as in VOA).
        XP, FP = torch.cat([X, kids], 1), torch.cat([F, Fc], 1)
        del kids
        order = FP.argsort(dim=1, stable=True)
        F_sorted = FP.gather(1, order)
        m = P + n_children
        in_pool = torch.arange(FP.shape[1], device=self.dev).unsqueeze(0) < m.unsqueeze(1)
        mean = torch.where(in_pool, F_sorted, self._full((), 0.0)).sum(1) / m.to(self.dt)

        # Exploitation (Sec. 3.3.3.1): intensity + 1 when the pool mean did not improve.
        self.intensity = self.intensity + (active & ~(mean < self.prev_mean)).long()
        self.prev_mean = torch.where(active, mean, self.prev_mean)

        # Antivirus (Eq. 3-1): amount ~ U{0, ..., m - s}; then the population cap (Sec. 3.3.3.2).
        amount = torch.minimum((self._rand(R) * (m - s + 1).to(self.dt)).long(), m - s)
        amount = torch.where(active, amount, torch.zeros_like(amount))
        keep = antivirus_keep(F_sorted, mean, m, s, amount, self._rand(R, FP.shape[1]))
        P_new = keep.sum(1)
        P_new = torch.where(P_new > c.max_population, torch.full_like(P_new, c.n_initial), P_new)

        # Plan the next replication now: the sizes it needs travel with this step's new width.
        self.iterations += active.long()
        next_children = self._n_children(P_new, self.fes)
        next_C, next_N, P_max = self._sync(next_children, P_new)

        # Survivors, in rank order: compose the ranking with the compaction of the kept slots so
        # the pool is gathered once.
        compact = (~keep).to(torch.uint8).argsort(dim=1, stable=True)
        W = min(_round_up(P_max, self.wm), FP.shape[1])
        survivors = order.gather(1, compact[:, :W])
        self.X = XP.gather(1, survivors.unsqueeze(-1).expand(R, W, n))
        F_new = FP.gather(1, survivors)
        self.F = torch.where(torch.arange(W, device=self.dev).unsqueeze(0) < P_new.unsqueeze(1), F_new,
                             self._full((), PAD))
        self.P = P_new
        self._record(fes_before)
        return next_children, next_C, next_N

    def _record(self, fes_before: torch.Tensor) -> None:
        """Store best value, population and intensity at every FE checkpoint passed since ``fes_before``."""
        hit = (self.cps.unsqueeze(0) > fes_before.unsqueeze(1)) & (self.cps.unsqueeze(0) <= self.fes.unsqueeze(1))
        self.trace_f = torch.where(hit, self.best_f.unsqueeze(1), self.trace_f)
        self.trace_fes = torch.where(hit, self.fes.unsqueeze(1), self.trace_fes)
        self.trace_pop = torch.where(hit, self.P.unsqueeze(1), self.trace_pop)
        self.trace_int = torch.where(hit, self.intensity.unsqueeze(1), self.trace_int)

    def _results(self) -> List[RunResult]:
        f_opt = self.problem.f_opt
        best_f = self.best_f.cpu().double().numpy()
        best_x = self.best_x.cpu().double().numpy()
        tf = self.trace_f.cpu().double().numpy()
        tfe, tp, ti, fes, its = (t.cpu().numpy() for t in (self.trace_fes, self.trace_pop, self.trace_int,
                                                           self.fes, self.iterations))
        # The best value can never be below the optimum, up to the rounding of the working precision.
        tol = math.sqrt(torch.finfo(self.dt).eps) * max(1.0, abs(f_opt))
        out = []
        for r in range(self.R):
            if best_f[r] < f_opt - tol:
                raise AssertionError(f"run {r}: value {best_f[r]!r} below the known optimum {f_opt!r}")
            hit = tfe[r] > 0
            out.append(RunResult(
                best_x=best_x[r], best_f=float(best_f[r]), best_error=abs(float(best_f[r]) - f_opt),
                fes=int(fes[r]), iterations=int(its[r]),
                trace=[(int(a), abs(float(b) - f_opt)) for a, b in zip(tfe[r][hit], tf[r][hit])],
                history=[(int(a), int(b), int(c)) for a, b, c in zip(tfe[r][hit], tp[r][hit], ti[r][hit])],
                config=asdict(self.c)))
        return out


def optimize(benchmark: str, dim: int, max_fes: int, seed: int, n_runs: int = 1, device: str = "auto",
             dtype: str = "float64", **config) -> BatchResult:
    """One-liner: ``n_runs`` independent VOA-GPU runs on one benchmark."""
    return VOAGPU(VOAConfig(**config), device, dtype).run(BatchProblem(get_benchmark(benchmark), dim, max_fes, n_runs), seed)
