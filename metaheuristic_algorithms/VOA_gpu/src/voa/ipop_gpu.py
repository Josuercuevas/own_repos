"""IPOP-CMA-ES-GPU: the IPOP-CMA-ES of ``voa.ipop`` batched on a PyTorch device.

The second algorithm of the study, built with the three ingredients of VOA-GPU:

* **Padded state.** Run ``r`` has population size ``λ[r]``, which doubles at each of its restarts;
  independent runs restart at different times, so the batch is ragged. Samples live in
  (R, Λ, n) tensors with ``Λ = max λ[r]``; slot ``k ≥ λ[r]`` is padding, ranked +inf, with weight 0.
* **Prefix-sum evaluation.** Only the ``v[r] = min(λ[r], remaining FEs)`` real samples of every
  run are evaluated, gathered through a prefix sum and ``searchsorted`` as in VOA-GPU.
* **One synchronisation per iteration.** The host needs only Λ and the number of samples of the
  next iteration; both travel in one device→host transfer, with the NaN/-inf flag.

Per-run strategy parameters (weights, learning rates, damping) are tensors computed from ``λ[r]``;
the covariance matrices are decomposed by one batched ``torch.linalg.eigh`` per iteration.
Everything else follows ``voa.ipop`` line by line (see its docstring for the specification).
"""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import List, Tuple, Union

import torch

from .device import Timer, resolve_device, resolve_dtype
from .gpu import INF, BatchProblem, BatchResult, _Objective
from .ipop import IPOPConfig, default_lambda
from .result import RunResult, fe_checkpoints


class IPOPGPU:
    """Many independent IPOP-CMA-ES runs at once on one PyTorch device."""

    name = "IPOP-CMA-ES-GPU"

    def __init__(self, config: IPOPConfig = IPOPConfig(), device: Union[str, torch.device] = "auto",
                 dtype: Union[str, torch.dtype] = "float64", chunk_elements: int = 1 << 26):
        self.config = config
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.dtype = resolve_dtype(dtype, self.device) if isinstance(dtype, str) else dtype
        self.chunk_elements = chunk_elements
        #: share of the padded sample slots (R·Λ per iteration) that held real samples, last batch
        self.last_fill: float = float("nan")

    def run(self, problem: BatchProblem, seed: int) -> BatchResult:
        """Run ``problem.n_runs`` independent IPOP-CMA-ES runs together, seeded by ``seed``."""
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        with torch.no_grad(), Timer(self.device) as timer:
            batch = _IPOPBatch(self, problem, seed)
            runs = batch.run()
        self.last_fill = batch.real_slots / max(1, batch.padded_slots)
        return BatchResult(device=str(self.device), dtype=str(self.dtype).replace("torch.", ""),
                           seed=int(seed), seconds=timer.seconds, runs=runs,
                           peak_memory_bytes=torch.cuda.max_memory_allocated(self.device) if cuda else None)


class _IPOPBatch:
    def __init__(self, algo: IPOPGPU, problem: BatchProblem, seed: int):
        self.c, self.problem = algo.config, problem
        self.dev, self.dt = algo.device, algo.dtype
        self.R, self.n = problem.n_runs, problem.dim
        self.lo, self.hi = float(problem.benchmark.lower), float(problem.benchmark.upper)
        self.sigma0 = self.c.sigma0_fraction * (self.hi - self.lo)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))
        self.objective = _Objective(problem, self.dev, self.dt, algo.chunk_elements)
        self.runs = torch.arange(self.R, device=self.dev)
        self.invalid_value = torch.zeros((), dtype=torch.bool, device=self.dev)
        n = self.n
        self.chi = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        self.cps = torch.tensor(fe_checkpoints(problem.max_fes), device=self.dev)
        K = self.cps.numel()
        self.trace_f = torch.full((self.R, K), INF, device=self.dev, dtype=self.dt)
        self.trace_fes, self.trace_lam, self.trace_rst = (self._ints((self.R, K)) for _ in range(3))

    # ---- helpers --------------------------------------------------------------------------------
    def _ints(self, shape, value: int = 0) -> torch.Tensor:
        return torch.full(shape, value, device=self.dev, dtype=torch.int64)

    def _zeros(self, *shape: int) -> torch.Tensor:
        return torch.zeros(shape, device=self.dev, dtype=self.dt)

    def _eye(self, R: int) -> torch.Tensor:
        return torch.eye(self.n, device=self.dev, dtype=self.dt).expand(R, self.n, self.n).clone()

    def _params(self, lam: torch.Tensor, width: int) -> None:
        """Strategy parameters of every run from its population size (Hansen's defaults)."""
        n, dt = self.n, self.dt
        mu = lam // 2
        i = torch.arange(1, width + 1, device=self.dev, dtype=dt).unsqueeze(0)
        raw = torch.log((lam.to(dt).unsqueeze(1) + 1) / 2) - torch.log(i)
        raw = torch.where(i <= mu.to(dt).unsqueeze(1), raw, torch.zeros((), device=self.dev, dtype=dt))
        self.w = raw / raw.sum(1, keepdim=True)
        mueff = 1.0 / (self.w ** 2).sum(1)
        self.mueff = mueff
        self.cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        self.cs = (mueff + 2) / (n + mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + mueff)
        self.cmu = torch.minimum(1 - self.c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        self.damps = 1 + 2 * torch.clamp(torch.sqrt((mueff - 1) / (n + 1)) - 1, min=0) + self.cs
        self.window = self.c.hist_base + torch.ceil(self.c.hist_factor * n / lam.to(dt)).long()

    def _restart(self, mask: torch.Tensor) -> None:
        """(Re)initialise the CMA-ES state of the runs in ``mask``: a uniformly random mean."""
        R, n = self.R, self.n
        m0 = torch.rand((R, n), generator=self.gen, device=self.dev, dtype=self.dt) * (self.hi - self.lo) + self.lo
        mk, mk3 = mask.unsqueeze(1), mask.view(R, 1, 1)
        self.m = torch.where(mk, m0, self.m)
        self.sigma = torch.where(mask, torch.full_like(self.sigma, self.sigma0), self.sigma)
        eye = self._eye(R)
        self.C = torch.where(mk3, eye, self.C)
        self.B = torch.where(mk3, eye, self.B)
        self.D = torch.where(mk, torch.ones_like(self.D), self.D)
        self.pc = torch.where(mk, torch.zeros_like(self.pc), self.pc)
        self.ps = torch.where(mk, torch.zeros_like(self.ps), self.ps)
        self.g = torch.where(mask, torch.zeros_like(self.g), self.g)
        self.hist_n = torch.where(mask, torch.zeros_like(self.hist_n), self.hist_n)

    def _sync(self) -> Tuple[int, int]:
        """The one device→host transfer of an iteration: Λ and the number of samples to evaluate."""
        v = torch.minimum(self.lam, self.problem.max_fes - self.fes).clamp(min=0)
        out = torch.stack([self.lam.max(), v.sum(), self.invalid_value.long()]).tolist()
        if out[2]:
            raise FloatingPointError(f"{self.problem.benchmark.key}: the objective returned NaN or -inf")
        self.v = v
        return out[0], out[1]

    # ---- the run --------------------------------------------------------------------------------
    def run(self) -> List[RunResult]:
        """Run the batch to the end of every run's budget; one host synchronization per generation."""
        R, n = self.R, self.n
        self.lam = self._ints((R,), default_lambda(n))
        self.restarts = self._ints((R,))
        self.fes = self._ints((R,))
        self.iterations = self._ints((R,))
        self.best_f = torch.full((R,), INF, device=self.dev, dtype=self.dt)
        self.best_x = self._zeros(R, n)
        self.m, self.sigma, self.D = self._zeros(R, n), self._zeros(R), self._zeros(R, n)
        self.C, self.B = self._eye(R), self._eye(R)
        self.pc, self.ps = self._zeros(R, n), self._zeros(R, n)
        self.g, self.hist_n = self._ints((R,)), self._ints((R,))
        # best value of each of the last H iterations (ring buffer); λ only grows, so the window
        # 10 + ⌈30 n / λ⌉ of every run fits in H, the window at the initial λ
        self.H = self.c.hist_base + math.ceil(self.c.hist_factor * n / default_lambda(n))
        self.hist = self._zeros(R, self.H)
        self._restart(torch.ones(R, dtype=torch.bool, device=self.dev))
        L, N = self._sync()
        self._params(self.lam, L)
        self.real_slots = self.padded_slots = 0
        while N > 0:
            self.real_slots += N
            self.padded_slots += self.R * L
            L, N = self._iterate(L, N)
        return self._results()

    def _iterate(self, L: int, N: int) -> Tuple[int, int]:
        c, R, n, dt = self.c, self.R, self.n, self.dt
        lam, v = self.lam, self.v
        k = torch.arange(L, device=self.dev).unsqueeze(0)
        real = k < lam.unsqueeze(1)                                     # (R, L): slots of λ[r]
        # Sampling: y = B·(D ⊙ z) ~ N(0, C); x = m + σ·y; evaluated at its projection on the box.
        Z = torch.randn((R, L, n), generator=self.gen, device=self.dev, dtype=dt)
        Y = torch.bmm(Z * self.D.unsqueeze(1), self.B.transpose(1, 2))
        del Z
        # Evaluated at its mirror image in the box (as voa.ipop); the update uses the sample itself.
        span = self.hi - self.lo
        Xc = torch.remainder(self.m.unsqueeze(1) + self.sigma.view(R, 1, 1) * Y - self.lo, 2 * span)
        Xc.sub_(span).abs_().neg_().add_(self.lo + span).clamp_(self.lo, self.hi)   # clamp: rounding only
        # Evaluation of the first v[r] samples of every run (prefix sum, no synchronisation).
        ends = v.cumsum(0)
        flat = torch.arange(N, device=self.dev)
        rr = torch.searchsorted(ends, flat, right=True)
        kk = flat - (ends - v)[rr]
        F = torch.full((R, L), INF, device=self.dev, dtype=dt)
        Fv = self.objective(Xc[rr, kk], rr)
        self.invalid_value |= (torch.isnan(Fv) | (Fv == -INF)).any()
        F[rr, kk] = Fv
        evaluated = k < v.unsqueeze(1)
        fes_before, self.fes = self.fes, self.fes + v
        best, arg = F.min(1)
        improved = best < self.best_f
        self.best_f = torch.where(improved, best, self.best_f)
        self.best_x = torch.where(improved.unsqueeze(1), Xc[self.runs, arg], self.best_x)
        del Xc
        active = v > 0
        self.iterations += active.long()
        upd = active & (v == lam)                                       # full iterations update the state

        # Ranking by f of the mirrored samples; padding ranks last.
        Fr = torch.where(real & evaluated, F, torch.full_like(F, INF))
        order = Fr.argsort(dim=1, stable=True)
        Mu = max(1, L // 2)
        w = self.w[:, :Mu]
        Ys = Y.gather(1, order[:, :Mu].unsqueeze(-1).expand(R, Mu, n))
        del Y
        yw = torch.einsum("rk,rkn->rn", w, Ys)
        span = self.hi - self.lo
        m_new = torch.remainder(self.m + self.sigma.unsqueeze(1) * yw - self.lo, 2 * span) + self.lo
        g_new = self.g + 1
        cs, cc, c1, cmu, mueff = self.cs, self.cc, self.c1, self.cmu, self.mueff
        Byw = torch.bmm(self.B.transpose(1, 2), yw.unsqueeze(-1)).squeeze(-1) / self.D
        ps = (1 - cs).unsqueeze(1) * self.ps + torch.sqrt(cs * (2 - cs) * mueff).unsqueeze(1) * \
            torch.bmm(self.B, Byw.unsqueeze(-1)).squeeze(-1)
        norm_ps = ps.norm(dim=1)
        hs = (norm_ps / torch.sqrt(1 - (1 - cs) ** (2 * g_new.to(dt)))
              < (1.4 + 2.0 / (n + 1)) * self.chi).to(dt)
        pc = (1 - cc).unsqueeze(1) * self.pc + (hs * torch.sqrt(cc * (2 - cc) * mueff)).unsqueeze(1) * yw
        coef = 1 - c1 - cmu + (1 - hs) * c1 * cc * (2 - cc)
        rank_mu = torch.bmm((Ys * w.unsqueeze(-1)).transpose(1, 2), Ys)
        del Ys
        C = (coef.view(R, 1, 1) * self.C + c1.view(R, 1, 1) * pc.unsqueeze(2) * pc.unsqueeze(1)
             + cmu.view(R, 1, 1) * rank_mu)
        del rank_mu
        sigma = self.sigma * torch.exp((cs / self.damps) * (norm_ps / self.chi - 1))
        C = (C + C.transpose(1, 2)) / 2
        finite = torch.isfinite(C).flatten(1).all(1) & torch.isfinite(sigma)
        D2, B = torch.linalg.eigh(torch.where(finite.view(R, 1, 1), C, self._eye(R)))

        # Restart criteria (as voa.ipop), for the runs that updated.
        best_it = Fr.gather(1, order[:, :1]).squeeze(1)
        H = self.H
        slot = self.hist_n % H
        hist = self.hist.scatter(1, slot.unsqueeze(1), best_it.unsqueeze(1))
        hist_n = self.hist_n + 1
        age = (slot.unsqueeze(1) - torch.arange(H, device=self.dev).unsqueeze(0)) % H   # 0 = newest
        inwin = age < self.window.unsqueeze(1)
        full = hist_n >= self.window
        h_hi = torch.where(inwin, hist, torch.full_like(hist, -INF)).max(1).values
        h_lo = torch.where(inwin, hist, torch.full_like(hist, INF)).min(1).values
        Frr = torch.where(real, Fr, torch.full_like(Fr, -INF))
        equal_fun = full & (h_hi == h_lo)
        tol_fun = full & ((torch.maximum(h_hi, Frr.max(1).values)
                           - torch.minimum(h_lo, Fr.min(1).values)) < c.tol_fun)
        sd = sigma.unsqueeze(1) * torch.sqrt(torch.diagonal(C, dim1=1, dim2=2).clamp(min=0))
        tx = c.tol_x * self.sigma0
        tol_x = (sd < tx).all(1) & ((sigma.unsqueeze(1) * pc).abs() < tx).all(1)
        i_ax = (g_new % n).unsqueeze(1)
        b_ax = B.gather(2, i_ax.unsqueeze(1).expand(R, n, 1)).squeeze(2)
        d_ax = D2.gather(1, i_ax).squeeze(1).clamp(min=0)
        axis = (0.1 * sigma * torch.sqrt(d_ax)).unsqueeze(1) * b_ax
        no_axis = (m_new + axis == m_new).all(1)
        no_coord = (m_new + 0.2 * sd == m_new).any(1)
        restart = (~finite | (D2.min(1).values <= 0) | equal_fun | tol_fun | tol_x | no_axis | no_coord
                   | (D2.max(1).values > c.max_condition * D2.min(1).values)
                   | (sigma * torch.sqrt(D2.max(1).values) > c.max_sigma_ratio * self.sigma0))

        u, u2, u3 = upd.unsqueeze(1), upd.unsqueeze(1), upd.view(R, 1, 1)
        self.m = torch.where(u, m_new, self.m)
        self.ps, self.pc = torch.where(u, ps, self.ps), torch.where(u, pc, self.pc)
        self.C = torch.where(u3, C, self.C)
        self.B = torch.where(u3, B, self.B)
        self.D = torch.where(u2, torch.sqrt(D2.clamp(min=0)), self.D)
        self.sigma = torch.where(upd, sigma, self.sigma)
        self.g = torch.where(upd, g_new, self.g)
        self.hist = torch.where(u, hist, self.hist)
        self.hist_n = torch.where(upd, hist_n, self.hist_n)

        # IPOP: a restart doubles λ (only when budget is left, as in voa.ipop).
        rs = upd & restart & (self.fes < self.problem.max_fes)
        self.lam = torch.where(rs, lam * c.pop_factor, lam)
        self.restarts = self.restarts + rs.long()
        self._restart(rs)
        self._record(fes_before)
        L_next, N_next = self._sync()
        self._params(self.lam, L_next)
        return L_next, N_next

    def _record(self, fes_before: torch.Tensor) -> None:
        hit = (self.cps.unsqueeze(0) > fes_before.unsqueeze(1)) & (self.cps.unsqueeze(0) <= self.fes.unsqueeze(1))
        self.trace_f = torch.where(hit, self.best_f.unsqueeze(1), self.trace_f)
        self.trace_fes = torch.where(hit, self.fes.unsqueeze(1), self.trace_fes)
        self.trace_lam = torch.where(hit, self.lam.unsqueeze(1), self.trace_lam)
        self.trace_rst = torch.where(hit, self.restarts.unsqueeze(1), self.trace_rst)

    def _results(self) -> List[RunResult]:
        f_opt = self.problem.f_opt
        best_f = self.best_f.cpu().double().numpy()
        best_x = self.best_x.cpu().double().numpy()
        tf = self.trace_f.cpu().double().numpy()
        tfe, tl, trs, fes, its = (t.cpu().numpy() for t in (self.trace_fes, self.trace_lam, self.trace_rst,
                                                            self.fes, self.iterations))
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
                history=[(int(a), int(b), int(c)) for a, b, c in zip(tfe[r][hit], tl[r][hit], trs[r][hit])],
                config=asdict(self.c)))
        return out
