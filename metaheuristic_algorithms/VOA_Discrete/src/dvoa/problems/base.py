"""Common interface of the benchmark problems.

Every algorithm in ``dvoa.algorithms`` sees a problem only through this interface, so all of them
use exactly the same representation, local search, perturbation moves and objective code.

Conventions
-----------
* A solution is a 1-D ``np.int64`` array (a permutation or an assignment vector).
* ``key(sol)`` is the value every algorithm minimises. For a feasible solution it is the
  objective for minimisation problems and minus the objective for maximisation problems. An
  infeasible solution gets ``infeasible_offset + violation``, which is larger than the key of
  every feasible solution, so feasible solutions always rank first.
* ``objective(sol)`` returns ``(value, feasible)`` in the problem's own sense; it is what the
  experiments report.
* Randomness: problems never draw random numbers themselves. Every random choice is made with
  the ``numpy.random.Generator`` passed in, so a run is fully determined by its seed. The numba
  kernels are deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Reference:
    """Best known value of an instance and where it comes from (``data/bks.csv``)."""
    value: Optional[float]
    status: str = "unknown"          # optimal | best_known | unknown | fixed_fleet (CVRP, not comparable)
    source: str = ""


class Problem:
    kind: str = ""
    name: str = ""
    sense: str = "min"
    size: int = 0                    # number of decision items (cities, customers, facilities, jobs)
    reference: Reference = Reference(None)
    # True when the reference value uses exactly the objective computed here, so that a feasible
    # value better than a proven optimum can only be a bug (see ``Budget`` in dvoa.algorithms).
    reference_comparable: bool = True
    infeasible_offset: float = np.inf

    @property
    def sign(self) -> float:
        return 1.0 if self.sense == "min" else -1.0

    @property
    def best_known(self) -> Optional[float]:
        return self.reference.value

    # --- to implement -------------------------------------------------------------------
    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def key(self, sol: np.ndarray) -> float:
        raise NotImplementedError

    def objective(self, sol: np.ndarray) -> Tuple[float, bool]:
        raise NotImplementedError

    def local_search(self, sol: np.ndarray) -> Tuple[np.ndarray, float]:
        """Deterministic descent to a local optimum. Returns (solution, key)."""
        raise NotImplementedError

    def perturb(self, sol: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
        """``strength`` random moves of the problem's kick neighbourhood (returns a copy)."""
        raise NotImplementedError

    def crossover(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def validate(self, sol: np.ndarray) -> None:
        """Raise ValueError if ``sol`` is not a well-formed solution (used by tests)."""
        raise NotImplementedError

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Dissimilarity of two solutions in [0, 1] (0 = same structure). Default, for
        sequence representations: the broken-pairs distance, the share of adjacencies of ``a``
        that are not adjacencies of ``b`` (cyclic, either orientation; Vidal et al. 2012).
        Assignment problems override it with the Hamming distance."""
        return broken_pairs(a, b)

    # --- helpers ------------------------------------------------------------------------
    def gap_percent(self, value: Optional[float]) -> Optional[float]:
        """Relative distance to the reference value in %, positive = worse than the reference."""
        bk = self.best_known
        if value is None or bk is None or bk == 0:
            return None
        return 100.0 * self.sign * (value - bk) / abs(bk)


# ------------------------------------------------------------------------------------------
# Generic permutation operators (used by several problems)
# ------------------------------------------------------------------------------------------
def order_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """OX (Davis 1985): copy a random slice of ``a``; fill the rest in the order of ``b``."""
    n = len(a)
    if n < 2:
        return a.copy()
    i, j = np.sort(rng.choice(n + 1, size=2, replace=False))
    child = np.full(n, -1, dtype=np.int64)
    child[i:j] = a[i:j]
    taken = np.zeros(n, dtype=bool)
    taken[a[i:j]] = True
    rest = b[~taken[b]]
    child[:i] = rest[:i]
    child[j:] = rest[i:]
    return child


def insert_moves(perm: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """``k`` random insert moves: take one element out and put it back at another position."""
    p = list(perm)
    n = len(p)
    if n < 2:
        return perm.copy()
    for _ in range(k):
        i, j = rng.choice(n, size=2, replace=False)
        p.insert(j, p.pop(i))
    return np.asarray(p, dtype=np.int64)


@njit(cache=True)
def broken_pairs(a, b):
    """Share of the cyclic, undirected adjacencies of permutation ``a`` absent from ``b``."""
    n = a.shape[0]
    if n < 3:
        return 0.0 if (a == b).all() else 1.0
    prev = np.empty(n, dtype=np.int64)
    nxt = np.empty(n, dtype=np.int64)
    for i in range(n):
        nxt[b[i]] = b[(i + 1) % n]
        prev[b[i]] = b[i - 1]
    broken = 0
    for i in range(n):
        u = a[i]
        v = a[(i + 1) % n]
        if nxt[u] != v and prev[u] != v:
            broken += 1
    return broken / n


def hamming(a: np.ndarray, b: np.ndarray) -> float:
    """Share of positions where two vectors differ."""
    return float(np.count_nonzero(a != b)) / max(1, a.shape[0])


def check_permutation(sol: np.ndarray, n: int) -> None:
    if sol.shape != (n,) or not np.array_equal(np.sort(sol), np.arange(n)):
        raise ValueError(f"not a permutation of 0..{n - 1}")
