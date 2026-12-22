"""The five discrete techniques of Chapter 6 (Sec. 6.2) plus clearly labelled variants.

An encoding owns the genotype of a virus and the two replication operators (one for strong,
one for common viruses), and decodes a genotype into a permutation of the problem's items.

========================  ===============================  ====================================
name                      genotype                         strong / common replication
========================  ===============================  ====================================
``spv``                   real keys in [0, 1]^n            Eq. 3-2 / Eq. 3-3; decode = argsort
``tf``                    real matrix in [-4, 4]^(n x n)   Eq. 3-2 / Eq. 3-3; decode = sigmoid
                                                           -> binary matrix -> permutation
``newton``                point M in the items' bounding   Eq. 3-2 / Eq. 3-3; decode = sort by
                          box                              force G*m1*m2/r^2 (strongest first)
``swap``                  permutation                      swap mutation, Ts = 0.95 / Tc = 0.75
``opt``                   permutation                      "1-opt" / "2-opt" as drawn in Fig 6.3
========================  ===============================  ====================================

Variants (not in the dissertation, offered because the literal operator has a known flaw):

* ``opt-corrected``: insert move (Lu et al. 2017) for strong, true 2-opt reversal for common.
* ``newton-mass``: the genotype also holds one mass per item, so the force order is no longer
  just the distance order and every permutation becomes reachable.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from .operators import (apply_with_probability, block_exchange, insert_move, repair_out_of_bounds,
                        rotate_one_cut, swap_mutation, two_opt_reversal, voa_replicate)
from .problems import PermutationProblem


class Encoding:
    name = ""
    uses_intensity = False

    def __init__(self, problem: PermutationProblem):
        self.problem = problem
        self.n = problem.n

    def init(self, m: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def strong(self, P: np.ndarray, intensity: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def common(self, P: np.ndarray, intensity: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def decode(self, G: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


# --------------------------------------------------------------------------- real-coded
class _RealCoded(Encoding):
    """Genotype searched with the continuous VOA operators (Eq. 3-2 strong, Eq. 3-3 common)."""
    uses_intensity = True
    dtype = np.float64

    def bounds(self):
        raise NotImplementedError

    def init(self, m, rng):
        lo, hi = self.bounds()
        return rng.uniform(lo, hi, (m,) + np.shape(lo)).astype(self.dtype)

    def _replicate(self, P, scale, rng):
        lo, hi = self.bounds()
        C = voa_replicate(P, np.asarray(scale, dtype=P.dtype), rng)
        return repair_out_of_bounds(C, lo, hi, rng)

    def strong(self, P, intensity, rng):
        return self._replicate(P, 1.0 / intensity, rng)

    def common(self, P, intensity, rng):
        return self._replicate(P, 1.0, rng)


class SmallestPositionValue(_RealCoded):
    """Sec. 6.2.1 (Tasgetiren et al.): the item with the smallest key comes first, and so on."""
    name = "spv"

    def bounds(self):
        return np.zeros(self.n), np.ones(self.n)

    def decode(self, G, rng):
        return np.argsort(G, axis=1, kind="stable")


class TransformationFunction(_RealCoded):
    """Sec. 6.2.2: each gene x_ij of a position-by-item matrix becomes a binary digit through the
    sigmoid S(x) = 1 / (1 + e^-x) (Eq. 6-1), using the usual stochastic rule b_ij = 1 if
    rand() < S(x_ij). The binary matrix is turned into a permutation position by position: take
    the unused item with b_ij = 1 and the largest S(x_ij); if there is none, the unused item with
    the largest S(x_ij). The dissertation gives no rule for this last step (see SPECIFICATION)."""
    name = "tf"
    dtype = np.float32
    VMAX = 4.0

    def bounds(self):
        v = np.float32(self.VMAX)
        return np.full((self.n, self.n), -v, np.float32), np.full((self.n, self.n), v, np.float32)

    def decode(self, G, rng):
        m, n = len(G), self.n
        out = np.empty((m, n), dtype=np.int64)
        for s in range(0, m, 128):
            S = 1.0 / (1.0 + np.exp(-G[s: s + 128].astype(np.float64)))
            B = rng.random(S.shape) < S
            k = len(S)
            unused = np.ones((k, n), dtype=bool)
            rows = np.arange(k)
            for pos in range(n):
                s_row = S[:, pos, :]
                with_one = np.where(B[:, pos, :] & unused, s_row, -1.0)
                fallback = np.where(unused, s_row, -1.0)
                pick = np.where(with_one.max(axis=1) >= 0, with_one.argmax(axis=1), fallback.argmax(axis=1))
                out[s + rows, pos] = pick
                unused[rows, pick] = False
        return out


class Newton(_RealCoded):
    """Sec. 6.2.5: a virus is the position of a body M. Each item i (a node at a fixed point
    p_i) is attracted with force F_i = G * m_M * m_i / r_i^2 (Eq. 6-2), r_i = |p_i - M|; the
    items sorted by decreasing force form the permutation. With constant G and masses this is
    exactly the order of increasing distance to M (see SPECIFICATION Sec. 2.5)."""
    name = "newton"
    G_CONST, M_MASS, ITEM_MASS = 1.0, 1.0, 1.0

    def __init__(self, problem):
        super().__init__(problem)
        self.points = np.asarray(problem.item_positions(), dtype=float)
        self.lo, self.hi = self.points.min(axis=0), self.points.max(axis=0)

    def bounds(self):
        return self.lo.copy(), self.hi.copy()

    def _force(self, M, masses):
        r2 = ((self.points[None, :, :] - M[:, None, :]) ** 2).sum(-1)
        with np.errstate(divide="ignore"):
            return self.G_CONST * self.M_MASS * masses / r2

    def decode(self, G, rng):
        F = self._force(G, self.ITEM_MASS)
        return np.argsort(-F, axis=1, kind="stable")


class NewtonWithMasses(Newton):
    """Variant: genotype = (M_x, M_y, m_1 .. m_n) with masses in [0.01, 1]."""
    name = "newton-mass"

    def bounds(self):
        return (np.concatenate([self.lo, np.full(self.n, 0.01)]),
                np.concatenate([self.hi, np.ones(self.n)]))

    def decode(self, G, rng):
        return np.argsort(-self._force(G[:, :2], G[:, 2:]), axis=1, kind="stable")


# --------------------------------------------------------------------------- permutation-coded
class _PermutationCoded(Encoding):
    def init(self, m, rng):
        return np.argsort(rng.random((m, self.n)), axis=1)

    def decode(self, G, rng):
        return G


class SwapMutation(_PermutationCoded):
    """Sec. 6.2.3 / Fig. 6.1, with Ts = 0.95 and Tc = 0.75 as stated in the text."""
    name = "swap"
    TS, TC = 0.95, 0.75

    def strong(self, P, intensity, rng):
        return swap_mutation(P, self.TS, rng)

    def common(self, P, intensity, rng):
        return swap_mutation(P, self.TC, rng)


class OneTwoOpt(_PermutationCoded):
    """Sec. 6.2.4 / Figs. 6.2-6.3: when rand() > T the whole solution gets one move: the
    one-cut exchange for strong viruses and the two-cut block exchange for common ones. The text
    gives no T for this technique; the default T = 0 applies the move to every child."""
    name = "opt"
    TS, TC = 0.0, 0.0
    strong_move: Callable = staticmethod(rotate_one_cut)
    common_move: Callable = staticmethod(block_exchange)

    def strong(self, P, intensity, rng):
        return apply_with_probability(P, self.strong_move, self.TS, rng)

    def common(self, P, intensity, rng):
        return apply_with_probability(P, self.common_move, self.TC, rng)


class OneTwoOptCorrected(OneTwoOpt):
    """Variant: insert move (strong) and true 2-opt segment reversal (common)."""
    name = "opt-corrected"
    strong_move = staticmethod(insert_move)
    common_move = staticmethod(two_opt_reversal)


ENCODINGS: Dict[str, type] = {c.name: c for c in (
    SmallestPositionValue, TransformationFunction, Newton, SwapMutation, OneTwoOpt,
    OneTwoOptCorrected, NewtonWithMasses)}
DISSERTATION_METHODS = ("spv", "tf", "newton", "swap", "opt")  # Tables 6.1 - 6.5, in order


def make_encoding(name: str, problem: PermutationProblem) -> Encoding:
    if name not in ENCODINGS:
        raise ValueError(f"unknown encoding {name!r}; choose from {sorted(ENCODINGS)}")
    return ENCODINGS[name](problem)
