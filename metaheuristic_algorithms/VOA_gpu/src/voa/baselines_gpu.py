"""GA-GPU, PSO-GPU, DE-GPU and ABC-GPU: the fixed-population baselines batched on a PyTorch device.

Each class runs ``problem.n_runs`` independent runs of the algorithm of ``voa.baselines`` (see its
docstring for the specification) together, as tensors of shape (R, N, n). With a fixed population
this is the standard way to put a metaheuristic on a GPU, and it needs none of the machinery of
VOA-GPU: no padding, no prefix sums. These classes are the *easy case* of the study's speed
comparison. Only ABC's scout phase evaluates a run-dependent number of points (0 or 1 per run), so
its loop checks the per-run FE counters once per iteration.

Every operator transcribes its NumPy counterpart: same formulas, same distributions, different
random streams.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import List, Union

import torch

from .baselines import ABCConfig, DEConfig, GAConfig, PSOConfig
from .device import Timer, resolve_device, resolve_dtype
from .gpu import INF, BatchProblem, BatchResult, _Objective
from .result import RunResult, fe_checkpoints


class _BatchedBaseline:
    """Device, precision and the common ``run`` of the four batched baselines."""

    name = ""
    config_type = None

    def __init__(self, config=None, device: Union[str, torch.device] = "auto",
                 dtype: Union[str, torch.dtype] = "float64", chunk_elements: int = 1 << 26):
        self.config = config if config is not None else self.config_type()
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.dtype = resolve_dtype(dtype, self.device) if isinstance(dtype, str) else dtype
        self.chunk_elements = chunk_elements

    def run(self, problem: BatchProblem, seed: int) -> BatchResult:
        """Run ``problem.n_runs`` independent runs together, seeded by ``seed``."""
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        with torch.no_grad(), Timer(self.device) as timer:
            st = _State(self, problem, seed)
            self._run(st)
            runs = st.results(self.population_size(), asdict(self.config))
        return BatchResult(device=str(self.device), dtype=str(self.dtype).replace("torch.", ""),
                           seed=int(seed), seconds=timer.seconds, runs=runs,
                           peak_memory_bytes=torch.cuda.max_memory_allocated(self.device) if cuda else None)

    def population_size(self) -> int:
        raise NotImplementedError

    def _run(self, st: "_State") -> None:
        raise NotImplementedError


class _State:
    """Shared batch state: random stream, objective, per-run FE counters, best points, trace."""

    def __init__(self, algo: _BatchedBaseline, problem: BatchProblem, seed: int):
        self.problem, self.dev, self.dt = problem, algo.device, algo.dtype
        self.R, self.n, self.max_fes = problem.n_runs, problem.dim, problem.max_fes
        self.lo, self.hi = float(problem.benchmark.lower), float(problem.benchmark.upper)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))
        self.objective = _Objective(problem, self.dev, self.dt, algo.chunk_elements)
        self.runs = torch.arange(self.R, device=self.dev)
        self.fes = torch.zeros(self.R, dtype=torch.int64, device=self.dev)
        self.best_f = torch.full((self.R,), INF, device=self.dev, dtype=self.dt)
        self.best_x = torch.zeros((self.R, self.n), device=self.dev, dtype=self.dt)
        self.invalid = torch.zeros((), dtype=torch.bool, device=self.dev)
        self.iterations = 0
        self.cps = torch.tensor(fe_checkpoints(self.max_fes), device=self.dev)
        self.trace_f = torch.full((self.R, self.cps.numel()), INF, device=self.dev, dtype=self.dt)
        self.trace_fes = torch.zeros((self.R, self.cps.numel()), dtype=torch.int64, device=self.dev)

    # random numbers
    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=self.gen, device=self.dev, dtype=self.dt)

    def randint(self, high: int, shape) -> torch.Tensor:
        """Uniform integers in [0, high)."""
        return torch.randint(high, tuple(shape), generator=self.gen, device=self.dev)

    def lockstep(self, N: int):
        """Iterations of a fixed-size algorithm whose runs all spend N FEs per iteration (the last one
        possibly fewer): the FE count is the same for every run, so the host tracks it without
        synchronising."""
        used = min(N, self.max_fes)                    # the initial population
        while used < self.max_fes:
            self.iterations += 1
            yield
            used += min(N, self.max_fes - used)

    def uniform_box(self, *shape: int) -> torch.Tensor:
        return self.rand(*shape) * (self.hi - self.lo) + self.lo

    def distinct(self, N: int, i: torch.Tensor, k: int) -> torch.Tensor:
        """As ``voa.baselines.distinct_indices``, for an index tensor ``i`` of any shape."""
        out, excluded = [], [i]
        for j in range(k):
            r = self.randint(N - 1 - j, i.shape)
            for e in torch.sort(torch.stack(excluded, -1), dim=-1).values.unbind(-1):
                r = r + (r >= e).long()
            out.append(r)
            excluded.append(r)
        return torch.stack(out, -1)

    # evaluation within the budget
    @property
    def remaining(self) -> torch.Tensor:
        return self.max_fes - self.fes

    def evaluate(self, X: torch.Tensor, v: torch.Tensor = None) -> torch.Tensor:
        """F of the (R, K, n) candidates: the first ``v[r]`` of run r (default: as many as its budget
        allows) are evaluated and counted, the others are +inf."""
        R, K, n = X.shape
        v = self.remaining.clamp(0, K) if v is None else torch.minimum(v, self.remaining.clamp(0, K))
        F = self.objective(X.reshape(R * K, n), self.runs.repeat_interleave(K)).view(R, K)
        self.invalid |= (torch.isnan(F) | (F == -INF)).any()
        F = torch.where(torch.arange(K, device=self.dev).unsqueeze(0) < v.unsqueeze(1), F, torch.full_like(F, INF))
        best, arg = F.min(1)
        better = best < self.best_f
        self.best_f = torch.where(better, best, self.best_f)
        self.best_x = torch.where(better.unsqueeze(1), X[self.runs, arg], self.best_x)
        before, self.fes = self.fes, self.fes + v
        hit = (self.cps.unsqueeze(0) > before.unsqueeze(1)) & (self.cps.unsqueeze(0) <= self.fes.unsqueeze(1))
        self.trace_f = torch.where(hit, self.best_f.unsqueeze(1), self.trace_f)
        self.trace_fes = torch.where(hit, self.fes.unsqueeze(1), self.trace_fes)
        return F

    def results(self, pop: int, config: dict) -> List[RunResult]:
        if bool(self.invalid):
            raise FloatingPointError(f"{self.problem.benchmark.key}: the objective returned NaN or -inf")
        f_opt = self.problem.f_opt
        best_f, best_x = self.best_f.cpu().double().numpy(), self.best_x.cpu().double().numpy()
        tf, tfe, fes = self.trace_f.cpu().double().numpy(), self.trace_fes.cpu().numpy(), self.fes.cpu().numpy()
        tol = math.sqrt(torch.finfo(self.dt).eps) * max(1.0, abs(f_opt))
        out = []
        for r in range(self.R):
            if best_f[r] < f_opt - tol:
                raise AssertionError(f"run {r}: value {best_f[r]!r} below the known optimum {f_opt!r}")
            hit = tfe[r] > 0
            out.append(RunResult(best_x=best_x[r], best_f=float(best_f[r]), best_error=abs(float(best_f[r]) - f_opt),
                                 fes=int(fes[r]), iterations=self.iterations,
                                 trace=[(int(a), abs(float(b) - f_opt)) for a, b in zip(tfe[r][hit], tf[r][hit])],
                                 history=[(int(fes[r]), pop, 0)], config=config))
        return out


def _rows(X: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``X[r, idx[r, k]]`` for (R, N, n) ``X`` and (R, K) ``idx``."""
    return X.gather(1, idx.unsqueeze(-1).expand(-1, -1, X.shape[2]))


def _vals(F: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return F.gather(1, idx)


class GAGPU(_BatchedBaseline):
    """Real-coded generational GA, batched (specification: ``voa.baselines``)."""

    name, config_type = "GA-GPU", GAConfig

    def population_size(self) -> int:
        return self.config.pop_size

    def _run(self, st: _State) -> None:
        c, R, n, N = self.config, st.R, st.n, self.config.pop_size
        span, dt = st.hi - st.lo, st.dt
        X = st.uniform_box(R, N, n)
        F = st.evaluate(X)
        for _ in st.lockstep(N):
            a, b = st.randint(N, (R, N)), st.randint(N, (R, N))
            P = _rows(X, torch.where(_vals(F, b) < _vals(F, a), b, a))
            p1, p2 = P[:, 0::2], P[:, 1::2]
            u = st.rand(R, N // 2, n)
            beta = torch.where(u <= 0.5, (2 * u) ** (1 / (c.eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (c.eta_c + 1)))
            cross = (st.rand(R, N // 2, 1) < c.crossover_prob) & (st.rand(R, N // 2, n) < 0.5)
            c1 = torch.where(cross, 0.5 * ((1 + beta) * p1 + (1 - beta) * p2), p1)
            c2 = torch.where(cross, 0.5 * ((1 - beta) * p1 + (1 + beta) * p2), p2)
            O = torch.stack([c1, c2], 2).reshape(R, N, n)
            mut = st.rand(R, N, n) < 1.0 / n
            u = st.rand(R, N, n)
            delta = torch.where(u < 0.5, (2 * u) ** (1 / (c.eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (c.eta_m + 1)))
            O = torch.where(mut, O + delta * span, O).clamp_(st.lo, st.hi)
            FO = st.evaluate(O)
            best, worst = F.argmin(1), FO.argmax(1)
            elite = _vals(F, best.unsqueeze(1)).squeeze(1) < _vals(FO, worst.unsqueeze(1)).squeeze(1)
            w3 = worst.view(R, 1, 1).expand(R, 1, n)
            O.scatter_(1, w3, torch.where(elite.view(R, 1, 1), _rows(X, best.unsqueeze(1)), O.gather(1, w3)))
            FO.scatter_(1, worst.unsqueeze(1), torch.where(elite, _vals(F, best.unsqueeze(1)).squeeze(1),
                                                           _vals(FO, worst.unsqueeze(1)).squeeze(1)).unsqueeze(1))
            X, F = O, FO


class PSOGPU(_BatchedBaseline):
    """Global-best PSO with constriction coefficients, batched (specification: ``voa.baselines``)."""

    name, config_type = "PSO-GPU", PSOConfig

    def population_size(self) -> int:
        return self.config.swarm_size

    def _run(self, st: _State) -> None:
        c, R, n, N = self.config, st.R, st.n, self.config.swarm_size
        vmax = c.vmax_fraction * (st.hi - st.lo)
        X = st.uniform_box(R, N, n)
        V = torch.zeros_like(X)
        F = st.evaluate(X)
        PB, PF = X.clone(), F.clone()
        for _ in st.lockstep(N):
            G = _rows(PB, PF.argmin(1).unsqueeze(1))
            V = (c.w * V + c.c1 * st.rand(R, N, n) * (PB - X) + c.c2 * st.rand(R, N, n) * (G - X)).clamp_(-vmax, vmax)
            X = X + V
            out = (X < st.lo) | (X > st.hi)
            X, V = X.clamp(st.lo, st.hi), torch.where(out, torch.zeros_like(V), V)
            F = st.evaluate(X)
            better = (F < PF).unsqueeze(-1)
            PB, PF = torch.where(better, X, PB), torch.minimum(F, PF)


class DEGPU(_BatchedBaseline):
    """DE/rand/1/bin, batched (specification: ``voa.baselines``)."""

    name, config_type = "DE-GPU", DEConfig

    def population_size(self) -> int:
        return self.config.pop_size

    def _run(self, st: _State) -> None:
        c, R, n, N = self.config, st.R, st.n, self.config.pop_size
        X = st.uniform_box(R, N, n)
        F = st.evaluate(X)
        rows = torch.arange(N, device=st.dev).expand(R, N)
        cols = torch.arange(n, device=st.dev)
        for _ in st.lockstep(N):
            r = st.distinct(N, rows, 3)
            M = _rows(X, r[..., 0]) + c.F * (_rows(X, r[..., 1]) - _rows(X, r[..., 2]))
            jrand = st.randint(n, (R, N))
            take = (st.rand(R, N, n) < c.CR) | (cols == jrand.unsqueeze(-1))
            T = torch.where(take, M, X)
            bad = (T < st.lo) | (T > st.hi)
            T = torch.where(bad, st.uniform_box(R, N, n), T)
            FT = st.evaluate(T)
            keep = FT <= F
            X, F = torch.where(keep.unsqueeze(-1), T, X), torch.where(keep, FT, F)


class ABCGPU(_BatchedBaseline):
    """Artificial bee colony with synchronous phases, batched (specification: ``voa.baselines``)."""

    name, config_type = "ABC-GPU", ABCConfig

    def population_size(self) -> int:
        return self.config.n_sources

    def _move(self, st: _State, X: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        R, SN, n = X.shape
        m = src.shape[1]
        k = st.distinct(SN, src, 1)[..., 0]
        j = st.randint(n, (R, m))
        phi = st.rand(R, m) * 2 - 1
        C = _rows(X, src).clone()
        xj = C.gather(2, j.unsqueeze(-1)).squeeze(-1)
        xk = _rows(X, k).gather(2, j.unsqueeze(-1)).squeeze(-1)
        C.scatter_(2, j.unsqueeze(-1), (xj + phi * (xj - xk)).clamp(st.lo, st.hi).unsqueeze(-1))
        return C

    def _run(self, st: _State) -> None:
        c, R, n, SN = self.config, st.R, st.n, self.config.n_sources
        limit = c.limit_factor * n
        X = st.uniform_box(R, SN, n)
        F = st.evaluate(X)
        trial = torch.zeros((R, SN), dtype=torch.int64, device=st.dev)
        src = torch.arange(SN, device=st.dev).expand(R, SN)
        ones = torch.ones((R, SN), dtype=torch.int64, device=st.dev)
        while bool((st.remaining > 0).any()):            # one synchronisation per iteration
            st.iterations += 1
            # employed bees
            C = self._move(st, X, src)
            FC = st.evaluate(C)
            ok = FC < F
            X, F = torch.where(ok.unsqueeze(-1), C, X), torch.where(ok, FC, F)
            trial = torch.where(ok, torch.zeros_like(trial), trial + 1)
            # onlooker bees
            fit = torch.where(F >= 0, 1 / (1 + F), 1 + F.abs())
            tot = fit.sum(1, keepdim=True)
            p = torch.where(tot > 0, fit / tot, torch.full_like(fit, 1.0 / SN))
            cum = p.cumsum(1)
            u = st.rand(R, SN) * p.sum(1, keepdim=True)
            tgt = torch.searchsorted(cum.contiguous(), u.contiguous(), right=True).clamp(max=SN - 1)
            C = self._move(st, X, tgt)
            FC = st.evaluate(C)
            # best attempt per source: sort by F (stable), then by target (stable); first of each group
            o1 = FC.argsort(dim=1, stable=True)
            o2 = tgt.gather(1, o1).argsort(dim=1, stable=True)
            order = o1.gather(1, o2)
            ts = tgt.gather(1, order)
            first = torch.ones_like(ts, dtype=torch.bool)
            first[:, 1:] = ts[:, 1:] != ts[:, :-1]
            best = torch.zeros_like(first).scatter_(1, order, first)
            win = best & (FC < F.gather(1, tgt))
            # winners write to distinct sources (one winner per source at most)
            wt = torch.where(win, tgt, torch.full_like(tgt, SN))          # SN = a dummy slot
            Xp = torch.cat([X, X[:, :1]], 1).scatter(1, wt.unsqueeze(-1).expand(-1, -1, n), C)
            Fp = torch.cat([F, F[:, :1]], 1).scatter(1, wt, FC)
            X, F = Xp[:, :SN], Fp[:, :SN]
            attempts = torch.zeros_like(trial).scatter_add_(1, tgt, ones)
            improved = torch.zeros_like(trial).scatter_add_(1, tgt, win.long()) > 0
            trial = torch.where(improved, torch.zeros_like(trial), trial + attempts)
            # scout bee
            tmax, s = trial.max(1)
            done = (tmax > limit) & (st.remaining > 0)    # a scout, and budget left for its evaluation
            new = st.uniform_box(R, 1, n)
            Fn = st.evaluate(new, done.long())
            s3 = s.view(R, 1, 1).expand(R, 1, n)
            X = X.scatter(1, s3, torch.where(done.view(R, 1, 1), new, X.gather(1, s3)))
            F = F.scatter(1, s.unsqueeze(1), torch.where(done, Fn[:, 0], F.gather(1, s.unsqueeze(1)).squeeze(1)).unsqueeze(1))
            trial = trial.scatter(1, s.unsqueeze(1), torch.where(done, torch.zeros_like(tmax), tmax).unsqueeze(1))


BATCHED_BASELINES = {"GA": GAGPU, "PSO": PSOGPU, "DE": DEGPU, "ABC": ABCGPU}
