"""VOA: the original continuous Virus Optimization Algorithm (Dissertation Chapter 3; Liang & Cuevas 2016).

NumPy, CPU, one run at a time. This is the baseline of the VOA-GPU study.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .operators import antivirus, repair_out_of_bounds, replicate_multiplicative, stable_sort_order
from .problem import Problem
from .result import OptimizationResult, downsample


@dataclass(frozen=True)
class VOAConfig:
    n_initial: int = 50  # Sec. 5.3: "the initial population for VOA is fixed to be 50 members"
    n_strong: int = 10
    growth_rate_strong: int = 8
    growth_rate_common: int = 2
    max_population: int = 1000  # Sec. 3.3.3: reduce to n_initial when exceeded

    def __post_init__(self) -> None:
        if min(self.n_initial, self.n_strong, self.growth_rate_strong, self.growth_rate_common) < 1:
            raise ValueError("all VOA parameters must be >= 1")
        if self.max_population < self.n_initial:
            raise ValueError("max_population must be >= n_initial")


class VOA:
    name = "VOA"

    def __init__(self, config: VOAConfig = VOAConfig()):
        self.config = config

    def run(self, problem: Problem, rng: np.random.Generator) -> OptimizationResult:
        c, n = self.config, problem.dim
        lo, hi = problem.lower, problem.upper

        X = rng.uniform(lo, hi, (min(c.n_initial, problem.remaining), n))
        F = problem.evaluate(X)
        order = stable_sort_order(F)
        X, F = X[order], F[order]

        intensity, prev_avg, it = 1, np.inf, 0
        history = []
        while problem.remaining > 0:
            it += 1
            s = min(c.n_strong, len(F))
            # Replication, Eq. (3-2) strong: v +/- rand/intensity * v ; Eq. (3-3) common: v +/- rand * v
            ps = np.repeat(X[:s], c.growth_rate_strong, axis=0)
            pc = np.repeat(X[s:], c.growth_rate_common, axis=0)
            parents = np.vstack([ps, pc])
            scale = np.ones((len(parents), 1))
            scale[: len(ps)] = 1.0 / intensity
            sign = rng.choice((-1.0, 1.0), parents.shape)
            children = replicate_multiplicative(parents, scale, sign * rng.random(parents.shape))
            children = children[: problem.remaining]
            repair_out_of_bounds(children, lo, hi, rng)
            Fc = problem.evaluate(children)

            X, F = np.vstack([X, children]), np.concatenate([F, Fc])
            order = stable_sort_order(F)
            X, F = X[order], F[order]

            # Updating the exploitation mechanism (Sec. 3.3.3.1)
            avg = F.mean()
            if not avg < prev_avg:
                intensity += 1
            prev_avg = avg

            keep, _ = antivirus(F, s, rng)
            X, F = X[keep], F[keep]
            if len(F) > c.max_population:
                X, F = X[: c.n_initial], F[: c.n_initial]
            history.append((problem.fes, len(F), intensity))

        return OptimizationResult(
            algorithm=self.name, benchmark=problem.benchmark.key, dim=n,
            best_x=problem.best_x, best_f=problem.best_f, best_error=problem.best_error,
            fes=problem.fes, iterations=it, trace=problem.trace,
            diagnostics={"config": asdict(c), "final_population": int(len(F)),
                         "history(fes,pop,intensity)": downsample(history)},
        )
