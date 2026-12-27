from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class OptimizationResult:
    """Outcome of one optimisation run."""

    algorithm: str
    benchmark: str
    dim: int
    best_x: np.ndarray
    best_f: float
    best_error: float  # |F(x) - F(x*)|
    fes: int
    iterations: int
    trace: List[Tuple[int, float]] = field(default_factory=list)  # (FEs, best error)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_x: bool = False) -> Dict[str, Any]:
        d = asdict(self)
        d["best_x"] = self.best_x.tolist() if include_x else None
        return d


def downsample(rows: List[Tuple], max_points: int = 200) -> List[Tuple]:
    if len(rows) <= max_points:
        return rows
    idx = np.unique(np.linspace(0, len(rows) - 1, max_points).astype(int))
    return [rows[i] for i in idx]
