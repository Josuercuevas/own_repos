"""The outcome of one optimisation run, shared by VOA and VOA-GPU."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

#: Number of log-spaced function-evaluation checkpoints of the convergence trace.
N_CHECKPOINTS = 60


def fe_checkpoints(max_fes: int, n: int = N_CHECKPOINTS) -> List[int]:
    """Log-spaced FE counts at which the convergence trace is recorded (always includes max_fes)."""
    cps = np.unique(np.geomspace(1, max_fes, n).astype(np.int64))
    return sorted(set(int(c) for c in cps) | {int(max_fes)})


@dataclass
class RunResult:
    """Outcome of one run.

    Attributes:
        best_x, best_f: the best point ever evaluated and its objective value.
        best_error: |best_f - f*|, the statistic of the dissertation's tables.
        fes: function evaluations used (equal to the budget).
        iterations: number of replications.
        trace: (FEs, best error so far) at every FE checkpoint passed.
        history: (FEs, population size, intensity) along the run.
        config: the VOA parameters of the run.
    """

    best_x: np.ndarray
    best_f: float
    best_error: float
    fes: int
    iterations: int
    trace: List[Tuple[int, float]] = field(default_factory=list)
    history: List[Tuple[int, int, int]] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def final_population(self) -> int:
        """Population size (VOA) or λ (IPOP-CMA-ES) at the end of the run."""
        return self.history[-1][1] if self.history else 0
