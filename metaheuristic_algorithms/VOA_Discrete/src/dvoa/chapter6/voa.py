"""The discrete VOA: the original VOA loop (Chapter 3) with a pluggable encoding (Chapter 6).

Chapter 6: "implementing VOA to solve discrete optimization problem by just using different
mechanism when generating candidate solutions". Everything else is the original VOA:
initialisation, strong/common classification by rank, replication with separate growth rates,
the intensity rule (Sec. 3.3.3.1), the antivirus (Eq. 3-1) and the population cap (Sec. 3.3.3).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .encodings import Encoding, make_encoding
from .evaluator import Evaluator
from .operators import antivirus
from .problems import PermutationProblem


@dataclass(frozen=True)
class VOAConfig:
    """Chapter 6 does not give the VOA settings used; these are the defaults of the original
    VOA used throughout the dissertation (initial population 50, Sec. 5.3) and the medium levels
    of the DoE in Table 5.1. See docs/SPECIFICATION.md Sec. 5."""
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
class RunResult:
    problem: str
    kind: str
    sense: str
    encoding: str
    best_value: Optional[float]
    best_known: Optional[float]
    gap_percent: Optional[float]
    best_perm: Optional[List[int]]
    fes: int
    iterations: int
    trace: List
    diagnostics: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


def _downsample(rows: List, k: int = 100) -> List:
    if len(rows) <= k:
        return rows
    idx = np.unique(np.linspace(0, len(rows) - 1, k).astype(int))
    return [rows[i] for i in idx]


class DiscreteVOA:
    def __init__(self, encoding: str, config: VOAConfig = VOAConfig()):
        self.encoding_name = encoding
        self.config = config

    def run(self, problem: PermutationProblem, max_fes: int, rng: np.random.Generator) -> RunResult:
        c = self.config
        enc: Encoding = make_encoding(self.encoding_name, problem)
        ev = Evaluator(problem, max_fes)

        G = enc.init(min(c.n_initial, ev.remaining), rng)
        F = ev.evaluate(enc.decode(G, rng))
        order = np.argsort(F, kind="stable")
        G, F = G[order], F[order]

        intensity, prev_avg, it = 1, np.inf, 0
        history = []
        while ev.remaining > 0:
            it += 1
            s = min(c.n_strong, len(F))
            n_s = min(s * c.growth_rate_strong, ev.remaining)
            n_c = min((len(F) - s) * c.growth_rate_common, ev.remaining - n_s)
            parts = []
            if n_s:
                parts.append(enc.strong(np.repeat(G[:s], c.growth_rate_strong, axis=0)[:n_s], intensity, rng))
            if n_c:
                parts.append(enc.common(np.repeat(G[s:], c.growth_rate_common, axis=0)[:n_c], intensity, rng))
            children = np.concatenate(parts)
            Fc = ev.evaluate(enc.decode(children, rng))

            G, F = np.concatenate([G, children]), np.concatenate([F, Fc])
            order = np.argsort(F, kind="stable")
            G, F = G[order], F[order]

            avg = F.mean()  # exploitation update (Sec. 3.3.3.1)
            if not avg < prev_avg:
                intensity += 1
            prev_avg = avg

            keep, _ = antivirus(F, s, rng)
            G, F = G[keep], F[keep]
            if len(F) > c.max_population:  # Sec. 3.3.3: back to the initial size
                G, F = G[: c.n_initial], F[: c.n_initial]
            history.append((ev.fes, len(F), intensity))

        return RunResult(
            problem=problem.name, kind=problem.kind, sense=problem.sense, encoding=enc.name,
            best_value=ev.best_value, best_known=problem.best_known, gap_percent=ev.gap_percent,
            best_perm=None if ev.best_perm is None else ev.best_perm.tolist(),
            fes=ev.fes, iterations=it, trace=ev.trace,
            diagnostics={"config": asdict(c), "final_population": int(len(F)),
                         "history(fes,pop,intensity)": _downsample(history)},
        )


def solve(instance: str, encoding: str, max_fes: int, seed: int, distance: str = "real",
          **config) -> RunResult:
    """Convenience wrapper: ``solve("berlin52", "swap", 100_000, seed=1)``."""
    from .problems import make_problem
    problem = make_problem(instance, distance=distance)
    return DiscreteVOA(encoding, VOAConfig(**config)).run(problem, max_fes, np.random.default_rng(seed))
