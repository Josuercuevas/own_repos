"""Self-adaptive Virus Optimization Algorithm (SaVOA), Dissertation Chapter 5.

Procedure (Figure 5.2):

    initialise 2 viruses with delta-values; S = 1, growth rates = 1
    repeat until the FE budget is spent:
        replicate the S strong viruses (growth_rate_strong children each)  Eq. (5-4)
        replicate the common viruses   (growth_rate_common children each)  Eq. (5-5)
        evaluate the new viruses, pool them with their predecessors
        apply the antivirus                                                Eq. (3-1)
        update the delta-values of the survivors                           Eq. (5-6), (5-7)
        update the number of strong viruses S                              Eq. (5-1)
        if no strong virus is new: update growth_rate_strong               Eq. (5-2)
        if no common virus is new: update growth_rate_common               Eq. (5-3)

Two places where the printed equations cannot be implemented literally are configurable
(see docs/SPECIFICATION.md):

* ``delta_update``: ``"lognormal"`` (default) is the standard self-adaptation rule the chapter
  cites (Schwefel / Hansen & Ostermeier / Back):
  ``delta <- delta * exp(N(0,1)/sqrt(2n) + N_i(0,1)/sqrt(2 sqrt(n)))``.
  ``"literal"`` is Eq. (5-6)/(5-7) exactly as printed:
  ``delta <- delta + exp(sqrt(2n) N(0,1) + sqrt(2 sqrt(n)) N_i(0,1))``, which can only grow.
* ``growth_reset``: ``"next_trigger"`` (default) lets a growth rate reach 10 and resets it to 1
  the next time an update is triggered, matching the trajectories of Figure 5.4;
  ``"immediate"`` resets as soon as the updated value is >= 10 (flowchart read literally).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from .operators import antivirus, repair_out_of_bounds, replicate_multiplicative, stable_sort_order
from .problem import Problem
from .result import OptimizationResult, downsample

def ceil_div(a: int, b: int) -> int:
    """Exact integer ceiling of a / b (avoids float round-off in Eq. 5-1 to 5-3)."""
    return -(-a // b)


DELTA_UPDATES = ("lognormal", "literal")
GROWTH_RESETS = ("next_trigger", "immediate")


@dataclass(frozen=True)
class SaVOAConfig:
    n_initial: int = 2  # Sec. 5.2: "always set to 2"
    initial_strong: int = 1
    initial_growth_rate: int = 1
    max_growth_rate: int = 10
    initial_delta: float = 1.0  # not given in the dissertation (assumption)
    delta_update: str = "lognormal"
    growth_reset: str = "next_trigger"
    max_population: int = 1000
    population_reset_size: Optional[int] = None  # None -> n_initial (Sec. 3.3.3.2)

    def __post_init__(self) -> None:
        if self.delta_update not in DELTA_UPDATES:
            raise ValueError(f"delta_update must be one of {DELTA_UPDATES}")
        if self.growth_reset not in GROWTH_RESETS:
            raise ValueError(f"growth_reset must be one of {GROWTH_RESETS}")
        if self.n_initial < 2 or not 1 <= self.initial_strong < self.n_initial:
            raise ValueError("need n_initial >= 2 and 1 <= initial_strong < n_initial")
        if not 1 <= self.initial_growth_rate < self.max_growth_rate:
            raise ValueError("need 1 <= initial_growth_rate < max_growth_rate")
        if self.initial_delta <= 0:
            raise ValueError("initial_delta must be > 0")
        reset = self.population_reset_size or self.n_initial
        if not self.initial_strong < reset <= self.max_population:
            raise ValueError("invalid population_reset_size / max_population")


class SaVOA:
    name = "SaVOA"

    def __init__(self, config: SaVOAConfig = SaVOAConfig()):
        self.config = config

    # Eq. (5-2)/(5-3) plus the reset rule at the maximum growth rate.
    def _update_growth(self, rate: int, killed: int, pop_before: int) -> int:
        cap = self.config.max_growth_rate
        if self.config.growth_reset == "next_trigger":
            if rate >= cap:
                return 1
            return min(cap, ceil_div(rate * (pop_before + killed), pop_before))
        new = ceil_div(rate * (pop_before + killed), pop_before)
        return 1 if new >= cap else new

    def _update_delta(self, D: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        m, n = D.shape
        g = rng.standard_normal((m, 1))  # one N(0,1) per virus
        loc = rng.standard_normal((m, n))  # N_i(0,1) per dimension
        if self.config.delta_update == "lognormal":
            return D * np.exp(g / math.sqrt(2.0 * n) + loc / math.sqrt(2.0 * math.sqrt(n)))
        with np.errstate(over="ignore"):
            step = np.exp(math.sqrt(2.0 * n) * g + math.sqrt(2.0 * math.sqrt(n)) * loc)
        return np.minimum(D + step, np.finfo(float).max)

    def run(self, problem: Problem, rng: np.random.Generator) -> OptimizationResult:
        c, n = self.config, problem.dim
        lo, hi = problem.lower, problem.upper
        reset_size = c.population_reset_size or c.n_initial

        X = rng.uniform(lo, hi, (min(c.n_initial, problem.remaining), n))
        F = problem.evaluate(X)
        D = np.full_like(X, c.initial_delta)
        order = stable_sort_order(F)
        X, F, D = X[order], F[order], D[order]

        S, gs, gc = c.initial_strong, c.initial_growth_rate, c.initial_growth_rate
        was_strong = np.arange(len(F)) < S
        prev_pop = len(F)
        it, history = 0, []

        while problem.remaining > 0:
            it += 1
            m = len(F)
            s = min(S, m)
            # Replication, Eq. (5-4)/(5-5): x <- x + delta * N(0,1) * x ; children inherit delta.
            idx = np.concatenate([np.repeat(np.arange(s), gs), np.repeat(np.arange(s, m), gc)])
            idx = idx[: problem.remaining]
            children = replicate_multiplicative(X[idx], D[idx], rng.standard_normal((len(idx), n)))
            repair_out_of_bounds(children, lo, hi, rng)
            Fc = problem.evaluate(children)

            # Pool predecessors and new viruses; newborns are flagged by born == it.
            X = np.vstack([X, children])
            F = np.concatenate([F, Fc])
            D = np.vstack([D, D[idx]])
            born_now = np.concatenate([np.zeros(m, bool), np.ones(len(idx), bool)])
            was_strong = np.concatenate([was_strong, np.zeros(len(idx), bool)])
            order = stable_sort_order(F)
            X, F, D, born_now, was_strong = X[order], F[order], D[order], born_now[order], was_strong[order]

            # Antivirus, Eq. (3-1): strong viruses are protected.
            pop_before = len(F)
            keep, killed = antivirus(F, s, rng)
            X, F, D, born_now, was_strong = X[keep], F[keep], D[keep], born_now[keep], was_strong[keep]
            pop_after = len(F)

            # Self-adaptation of the perturbation sizes, Eq. (5-6)/(5-7).
            D = self._update_delta(D, rng)

            # Number of strong viruses, Eq. (5-1).
            S = ceil_div(S * (max(prev_pop, pop_after) + pop_after - prev_pop), max(prev_pop, pop_after))
            S = min(max(S, 1), pop_after)
            prev_pop = pop_after

            # New-member flag V: newborn, or moved between the strong and common portions.
            is_strong = np.arange(pop_after) < S
            V = born_now | (is_strong != was_strong)
            if not V[:S].any():
                gs = self._update_growth(gs, killed, pop_before)
            if pop_after > S and not V[S:].any():
                gc = self._update_growth(gc, killed, pop_before)
            was_strong = is_strong

            if pop_after > c.max_population:  # Sec. 3.3.3.2: reduce to the initial size
                X, F, D, was_strong = X[:reset_size], F[:reset_size], D[:reset_size], was_strong[:reset_size]
                S = min(S, reset_size - 1)
                prev_pop = reset_size

            history.append((problem.fes, len(F), S, gs, gc, float(np.median(D))))

        return OptimizationResult(
            algorithm=f"{self.name}[{c.delta_update}]", benchmark=problem.benchmark.key, dim=n,
            best_x=problem.best_x, best_f=problem.best_f, best_error=problem.best_error,
            fes=problem.fes, iterations=it, trace=problem.trace,
            diagnostics={"config": asdict(c), "final_population": int(len(F)),
                         "history(fes,pop,S,gr_strong,gr_common,median_delta)": downsample(history)},
        )
