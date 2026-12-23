"""Operators of VOA (Dissertation Chapter 3): antivirus (Eq. 3-1), bound repair, replication."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def repair_out_of_bounds(X: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """Infeasible coordinates are discarded and regenerated uniformly inside the domain
    (Liang & Cuevas 2016, Sec. 3.3.2: "infeasible solutions are discarded and replacements
    are regenerated"). Operates in place and returns X."""
    bad = (X < lower) | (X > upper)
    if bad.any():
        rows, cols = np.nonzero(bad)
        X[rows, cols] = rng.uniform(lower[cols], upper[cols])
    return X


def replicate_multiplicative(parents: np.ndarray, scale: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """``child = parent + scale * noise * parent``: the relative perturbation shared by
    Eq. (3-2)/(3-3) (noise = +/-U(0,1)) and Eq. (5-4)/(5-5) (noise = N(0,1))."""
    return parents + scale * noise * parents


def antivirus(F_sorted: np.ndarray, n_strong: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    """Population maintenance, Eq. (3-1) and Sec. 3.3.3.2.

    ``F_sorted`` must be sorted ascending (best first); the first ``n_strong`` members are the
    strong viruses and are never killed. ``amount = rand(0, population - strong_members)``
    common viruses are killed: first the common viruses whose objective value is worse than or
    equal to the population average (worst first); if those are not enough, the remainder is
    drawn at random from the common viruses that are better than the average.

    Returns ``(keep_mask, n_killed)``.
    """
    m = F_sorted.shape[0]
    s = min(n_strong, m)
    keep = np.ones(m, dtype=bool)
    amount = int(rng.integers(0, m - s, endpoint=True))
    if amount == 0:
        return keep, 0
    common = np.arange(s, m)
    worse_mask = F_sorted[common] >= F_sorted.mean()
    worse, better = common[worse_mask], common[~worse_mask]
    if worse.size >= amount:
        kill = worse[worse.size - amount:]  # the worst ones (array is sorted ascending)
    else:
        extra = rng.choice(better, amount - worse.size, replace=False)
        kill = np.concatenate([worse, extra])
    keep[kill] = False
    return keep, amount


def stable_sort_order(F: np.ndarray) -> np.ndarray:
    return np.argsort(F, kind="stable")
