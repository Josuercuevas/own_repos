"""Operators.

* Continuous VOA replication (Eq. 3-2/3-3) and the antivirus (Eq. 3-1), identical to the ones
  in the VOA_SelfAdaptive package, used by the three encodings that search a real space
  (smallest position value, transformation function, Newton method).
* Permutation moves used directly on the permutation (swap mutation, Fig. 6.1; the "1-opt" and
  "2-opt" moves exactly as drawn in Fig. 6.3; and the standard insert / 2-opt reversal moves
  offered as corrected alternatives). All moves are vectorised over a batch of permutations
  and always return valid permutations.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


# --------------------------------------------------------------------------- continuous VOA
def voa_replicate(parents: np.ndarray, scale: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``child = v +/- rand * scale * v`` with an independent sign and U(0,1) per gene.
    Eq. (3-2) for strong viruses (scale = 1/intensity) and Eq. (3-3) for common ones (scale = 1)."""
    dt = np.float32 if parents.dtype == np.float32 else np.float64
    out = np.empty_like(parents)
    scale = np.broadcast_to(np.asarray(scale, dtype=parents.dtype), (len(parents),) + (1,) * (parents.ndim - 1))
    for s in range(0, len(parents), 256):  # row chunks keep the random temporaries small
        P = parents[s: s + 256]
        sign = np.where(rng.random(P.shape, dtype=dt) < 0.5, dt(-1), dt(1))
        noise = rng.random(P.shape, dtype=dt)
        out[s: s + 256] = P + scale[s: s + 256] * sign * noise * P
    return out


def repair_out_of_bounds(X: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """Genes outside the domain are redrawn uniformly inside it (Liang & Cuevas 2016). In place."""
    for s in range(0, len(X), 256):  # row chunks keep the index arrays small
        C = X[s: s + 256]
        bad = (C < lower) | (C > upper)
        if bad.any():
            idx = np.nonzero(bad)
            lo = np.broadcast_to(lower, C.shape)[idx]
            hi = np.broadcast_to(upper, C.shape)[idx]
            C[idx] = rng.uniform(lo, hi).astype(X.dtype, copy=False)
    return X


def antivirus(F_sorted: np.ndarray, n_strong: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    """Eq. (3-1): kill ``amount = rand(0, population - strong)`` common viruses: first those
    worse than or equal to the average (worst first), then random better-than-average ones.
    Strong viruses are never killed. ``F_sorted`` must be ascending. Returns (keep, killed)."""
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
        kill = worse[worse.size - amount:]
    else:
        kill = np.concatenate([worse, rng.choice(better, amount - worse.size, replace=False)])
    keep[kill] = False
    return keep, amount


# --------------------------------------------------------------------------- permutation moves
def _two_points(m: int, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Two distinct positions per row, returned as (lo, hi) with lo < hi."""
    a = rng.integers(0, n, m)
    b = (a + rng.integers(1, n, m)) % n
    return np.minimum(a, b), np.maximum(a, b)


def _gather(P: np.ndarray, src: np.ndarray) -> np.ndarray:
    return np.take_along_axis(P, src, axis=1)


def swap_mutation(P: np.ndarray, threshold: float, rng: np.random.Generator) -> np.ndarray:
    """Fig. 6.1: for every position i, draw rand(); if it is larger than the threshold T, swap
    position i with another position chosen at random. Expected swaps per child = (1 - T) * n."""
    C = P.copy()
    m, n = C.shape
    rows = np.arange(m)
    for i in range(n):
        hit = rng.random(m) > threshold
        if not hit.any():
            continue
        r = rows[hit]
        j = (i + rng.integers(1, n, r.size)) % n  # "any other variable"
        tmp = C[r, i].copy()
        C[r, i] = C[r, j]
        C[r, j] = tmp
    return C


def rotate_one_cut(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """"1-opt" exactly as drawn in Fig. 6.3(a): cut once at a random position k and exchange
    the two parts: ``x[k:] + x[:k]``. On a closed TSP tour this is the same tour."""
    m, n = P.shape
    return rotate_at(P, rng.integers(1, n, m))


def rotate_at(P: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``x[k:] + x[:k]`` for each row (k per row)."""
    n = P.shape[1]
    src = (np.arange(n)[None, :] + np.asarray(k)[:, None]) % n
    return _gather(P, src)


def block_exchange(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """"2-opt" exactly as drawn in Fig. 6.3(b): two cut points a < b, and the block x[a:b] is
    exchanged with the block before it: ``x[a:b] + x[:a] + x[b:]``."""
    m, n = P.shape
    if n < 3:  # only one two-cut exchange exists: swap the two elements
        return block_exchange_at(P, np.ones(m, dtype=int), np.full(m, n))
    # two distinct interior cut points 1 <= a < b <= n - 1, uniformly over all pairs
    lo, hi = _two_points(m, n - 1, rng)
    return block_exchange_at(P, lo + 1, hi + 1)


def block_exchange_at(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``x[a:b] + x[:a] + x[b:]`` for each row (0 < a < b <= n)."""
    n = P.shape[1]
    a, b = np.asarray(a)[:, None], np.asarray(b)[:, None]
    j = np.arange(n)[None, :]
    L = b - a
    src = np.where(j < L, a + j, np.where(j < b, j - L, j))
    return _gather(P, src)


def insert_move(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Insert move (Lu et al. 2017, Fig. 3): pick two positions lo < hi and move the element at
    hi to position lo, shifting lo..hi-1 one place to the right."""
    m, n = P.shape
    return insert_at(P, *_two_points(m, n, rng))


def insert_at(P: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Move the element at position hi to position lo (lo < hi) for each row."""
    n = P.shape[1]
    j = np.arange(n)[None, :]
    lo, hi = np.asarray(lo)[:, None], np.asarray(hi)[:, None]
    src = np.where(j == lo, hi, np.where((j > lo) & (j <= hi), j - 1, j))
    return _gather(P, src)


def two_opt_reversal(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Standard 2-opt (Croes 1958): reverse the segment between two positions lo < hi."""
    m, n = P.shape
    return reverse_at(P, *_two_points(m, n, rng))


def reverse_at(P: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Reverse positions lo..hi (inclusive) for each row."""
    n = P.shape[1]
    j = np.arange(n)[None, :]
    lo, hi = np.asarray(lo)[:, None], np.asarray(hi)[:, None]
    src = np.where((j >= lo) & (j <= hi), lo + hi - j, j)
    return _gather(P, src)


def apply_with_probability(P: np.ndarray, move, threshold: float, rng: np.random.Generator) -> np.ndarray:
    """Fig. 6.2: the move is applied to a whole solution when rand() > threshold."""
    C = P.copy()
    hit = rng.random(len(P)) > threshold
    if hit.any():
        C[hit] = move(P[hit], rng)
    return C
