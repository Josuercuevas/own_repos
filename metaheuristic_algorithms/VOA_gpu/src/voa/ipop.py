"""IPOP-CMA-ES: CMA-ES with restarts and increasing population size, the reference implementation.

NumPy, one run per call, the counterpart of ``voa.cpu.VOA`` for the second algorithm of the study.
Its batched version is ``voa.ipop_gpu.IPOPGPU``. Both follow the same specification, given here
once:

* CMA-ES with the default strategy parameters of Hansen's tutorial (arXiv:1604.00772, Table 1):
  ``λ = 4 + ⌊3 ln n⌋``, ``μ = ⌊λ/2⌋``, log-linear positive weights, cumulative step-size adaptation,
  rank-one and rank-μ covariance updates, ``c_m = 1``. The eigendecomposition of C is recomputed at
  every iteration.
* IPOP (Auger & Hansen, CEC 2005): when a restart criterion fires, the run starts again from a
  uniformly random mean with ``λ ← 2λ``. The run continues until the FE budget is spent.
* Restart criteria of Auger & Hansen (CEC 2005), checked after every iteration, with
  ``W = 10 + ⌈30 n / λ⌉``: *EqualFunVals*, the best values of the last ``W`` iterations are all
  equal; *TolFun*, those values and all values of the current iteration span less than ``tol_fun``;
  *TolX*, ``σ·p_c`` and ``σ·sqrt(diag C)`` are below ``tol_x·σ0`` in every coordinate;
  *NoEffectAxis*, adding ``0.1 σ sqrt(d_i) b_i`` (``i = g mod n``) leaves the mean unchanged;
  *NoEffectCoord*, adding ``0.2 σ sqrt(c_ii)`` leaves some coordinate of the mean unchanged;
  *ConditionCov*, ``cond(C) > max_condition``. A divergence guard, ``σ·sqrt(max eig C) >
  max_sigma_ratio·σ0``, is added; it never fired in the study.
* Box constraints (mirroring): the strategy works in R^n, and a sample ``x`` is evaluated at its
  mirror image in the box, ``T(x) = ℓ + w − |((x − ℓ) mod 2w) − w|`` with ``w = u − ℓ`` (reflection
  at the bounds, repeated periodically). The update uses the unmodified sample. ``T`` has period
  ``2w``, so after each update the mean is moved to its equivalent point in ``[ℓ, ℓ + 2w)``, which
  changes no future sample. Unlike projection, mirroring never makes the landscape flat when many
  coordinates leave the box (e.g. ``max_i |x_i|`` with ``σ0 = 0.3 w`` at 100D).
* The last iteration of a run evaluates only the first ``B − FEs`` samples and ends the run.

Because CMA-ES and VOA population sizes both change during a run (VOA at every replication,
IPOP-CMA-ES at every restart, which independent runs reach at different times), a batch of either is
ragged. The batched version uses the same padded layout and prefix-sum indexing as VOA-GPU.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np

from .cpu import Problem
from .result import RunResult


@dataclass(frozen=True)
class IPOPConfig:
    """Settings of IPOP-CMA-ES; the defaults are those of Auger & Hansen (2005) and Hansen's tutorial."""
    sigma0_fraction: float = 0.3      # σ0 = fraction · (u − ℓ)
    tol_fun: float = 1e-12
    tol_x: float = 1e-12              # relative to σ0
    max_condition: float = 1e14
    max_sigma_ratio: float = 1e8      # relative to σ0
    hist_base: int = 10               # EqualFunVals/TolFun window: hist_base + ⌈hist_factor · n / λ⌉
    hist_factor: float = 30.0
    pop_factor: int = 2               # λ ← pop_factor · λ at every restart


def mirror(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Mirror image of the rows of ``X`` in the box [lo, hi]: reflection at the bounds, periodic."""
    w = hi - lo
    return np.clip(lo + w - np.abs(np.mod(X - lo, 2.0 * w) - w), lo, hi)  # clip: rounding only


def default_lambda(n: int) -> int:
    """Default initial population size of CMA-ES, ``4 + ⌊3 ln n⌋``."""
    return 4 + int(math.floor(3.0 * math.log(n)))


def strategy_parameters(lam: int, n: int) -> Dict[str, object]:
    """Default CMA-ES parameters for population size ``lam`` in dimension ``n``."""
    mu = lam // 2
    w = math.log((lam + 1) / 2.0) - np.log(np.arange(1, mu + 1))
    w = w / w.sum()
    mueff = 1.0 / float((w ** 2).sum())
    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chi = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
    return dict(mu=mu, w=w, mueff=mueff, cc=cc, cs=cs, c1=c1, cmu=cmu, damps=damps, chi=chi)


class IPOPCMAES:
    """IPOP-CMA-ES, one run (NumPy)."""

    def __init__(self, config: IPOPConfig = IPOPConfig()):
        self.config = config

    def run(self, problem: Problem, rng: np.random.Generator) -> RunResult:
        """One IPOP-CMA-ES run on ``problem`` until its FE budget is spent; randomness comes from ``rng``."""
        c, n = self.config, problem.dim
        lo, hi = problem.lower, problem.upper
        sigma0 = c.sigma0_fraction * float(hi[0] - lo[0])
        with np.errstate(all="ignore"):
            return self._run(problem, rng, n, lo, hi, sigma0)

    def _run(self, problem, rng, n, lo, hi, sigma0) -> RunResult:
        c = self.config
        lam, restarts, iterations = default_lambda(n), 0, 0
        history = []  # (FEs, λ, restarts) at every restart and at the end
        while problem.remaining > 0:
            p = strategy_parameters(lam, n)
            mu, w = p["mu"], p["w"]
            m = rng.uniform(lo, hi)
            sigma, C, B, D = sigma0, np.eye(n), np.eye(n), np.ones(n)
            pc, ps = np.zeros(n), np.zeros(n)
            g, hist = 0, []                                          # best value of each iteration
            window = c.hist_base + math.ceil(c.hist_factor * n / lam)
            history.append((problem.fes, lam, restarts))
            while problem.remaining > 0:
                v = min(lam, problem.remaining)
                Y = (rng.standard_normal((lam, n)) * D) @ B.T        # rows ~ N(0, C)
                F = problem.evaluate(mirror(m + sigma * Y[:v], lo, hi))
                iterations += 1
                if v < lam:                                          # budget spent mid-iteration
                    break
                Fr = F
                order = np.argsort(Fr, kind="stable")
                Ys = Y[order[:mu]]
                yw = w @ Ys
                m = lo + np.mod(m + sigma * yw - lo, 2.0 * (hi - lo))   # same samples, bounded mean
                g += 1
                ps = (1 - p["cs"]) * ps + math.sqrt(p["cs"] * (2 - p["cs"]) * p["mueff"]) * (B @ ((B.T @ yw) / D))
                norm_ps = float(np.linalg.norm(ps))
                hs = norm_ps / math.sqrt(1 - (1 - p["cs"]) ** (2 * g)) < (1.4 + 2.0 / (n + 1)) * p["chi"]
                pc = (1 - p["cc"]) * pc + hs * math.sqrt(p["cc"] * (2 - p["cc"]) * p["mueff"]) * yw
                C = ((1 - p["c1"] - p["cmu"] + (1 - hs) * p["c1"] * p["cc"] * (2 - p["cc"])) * C
                     + p["c1"] * np.outer(pc, pc) + p["cmu"] * (Ys.T * w) @ Ys)
                sigma = sigma * math.exp((p["cs"] / p["damps"]) * (norm_ps / p["chi"] - 1))
                C = (C + C.T) / 2
                finite = bool(np.all(np.isfinite(C))) and math.isfinite(sigma)
                if finite:
                    D2, B = np.linalg.eigh(C)
                else:
                    D2 = np.full(n, np.nan)
                # restart criteria
                hist.append(float(Fr[order[0]]))
                del hist[:-window]
                full = len(hist) == window
                h_lo, h_hi = min(hist), max(hist)
                equal_fun = full and h_hi == h_lo
                tol_fun = full and max(h_hi, float(Fr.max())) - min(h_lo, float(Fr.min())) < c.tol_fun
                ok = finite and D2.min() > 0
                restart = (not ok or equal_fun or tol_fun
                           or D2.max() > c.max_condition * D2.min()
                           or sigma * math.sqrt(float(D2.max())) > c.max_sigma_ratio * sigma0)
                if not restart:
                    tx = c.tol_x * sigma0
                    sd = sigma * np.sqrt(np.diag(C))
                    axis = 0.1 * sigma * math.sqrt(float(D2[g % n])) * B[:, g % n]
                    restart = (bool(np.all(sd < tx) and np.all(np.abs(sigma * pc) < tx))
                               or bool(np.all(m + axis == m))                      # NoEffectAxis
                               or bool(np.any(m + 0.2 * sd == m)))                 # NoEffectCoord
                if restart:
                    if problem.remaining > 0:
                        lam *= c.pop_factor
                        restarts += 1
                    break
                D = np.sqrt(D2)
        history.append((problem.fes, lam, restarts))
        return RunResult(best_x=problem.best_x, best_f=problem.best_f, best_error=problem.best_error,
                         fes=problem.fes, iterations=iterations, trace=problem.trace, history=history,
                         config=asdict(self.config))
