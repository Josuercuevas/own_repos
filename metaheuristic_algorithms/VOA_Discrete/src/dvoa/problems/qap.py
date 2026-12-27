"""Quadratic assignment problem (QAPLIB, Koopmans-Beckmann form).

cost(p) = sum_ij A[i, j] * B[p[i], p[j]]  (facility i at location p[i]; general, asymmetric).

Local search: best-improvement pairwise exchange with the delta matrix and its O(1) update for
pairs disjoint from the last exchange (Taillard 1991, "Robust taboo search"). Kick: random
exchanges. Crossover: uniform-like permutation crossover that keeps the assignments shared by
both parents and fills the rest at random (Merz & Freisleben 2000, "UX").
"""
from __future__ import annotations

import numpy as np
from numba import njit

from ..instances import read_qaplib
from .base import hamming, Problem, Reference, check_permutation


@njit(cache=True)
def qap_cost(p, A, B):
    n = p.shape[0]
    s = 0.0
    for i in range(n):
        pi = p[i]
        for j in range(n):
            s += A[i, j] * B[pi, p[j]]
    return s


@njit(cache=True)
def swap_delta(p, A, B, r, s):
    """Cost change when exchanging the locations of facilities r and s (general matrices)."""
    pr, ps = p[r], p[s]
    d = (A[r, r] - A[s, s]) * (B[ps, ps] - B[pr, pr]) + (A[r, s] - A[s, r]) * (B[ps, pr] - B[pr, ps])
    for k in range(p.shape[0]):
        if k != r and k != s:
            pk = p[k]
            d += (A[k, r] - A[k, s]) * (B[pk, ps] - B[pk, pr]) + (A[r, k] - A[s, k]) * (B[ps, pk] - B[pr, pk])
    return d


@njit(cache=True)
def best_improvement(p0, A, B):
    n = p0.shape[0]
    p = p0.copy()
    if n < 2:
        return p
    delta = np.zeros((n, n))
    for i in range(n - 1):
        for j in range(i + 1, n):
            delta[i, j] = swap_delta(p, A, B, i, j)
    while True:
        best, r, s = -1e-9, -1, -1
        for i in range(n - 1):
            for j in range(i + 1, n):
                if delta[i, j] < best:
                    best, r, s = delta[i, j], i, j
        if r < 0:
            return p
        p[r], p[s] = p[s], p[r]
        for i in range(n - 1):
            for j in range(i + 1, n):
                if i != r and i != s and j != r and j != s:
                    pi, pj, pr, ps = p[i], p[j], p[r], p[s]
                    delta[i, j] += ((A[r, i] - A[r, j] + A[s, j] - A[s, i])
                                    * (B[ps, pi] - B[ps, pj] + B[pr, pj] - B[pr, pi])
                                    + (A[i, r] - A[j, r] + A[j, s] - A[i, s])
                                    * (B[pi, ps] - B[pj, ps] + B[pj, pr] - B[pi, pr]))
                else:
                    delta[i, j] = swap_delta(p, A, B, i, j)


class QAP(Problem):
    kind = "qap"
    sense = "min"

    def __init__(self, name: str, path, reference: Reference = Reference(None)):
        A, B = read_qaplib(path)
        self.name = name
        self.A = np.ascontiguousarray(A, dtype=np.float64)
        self.B = np.ascontiguousarray(B, dtype=np.float64)
        self.size = len(A)
        self.reference = reference

    def random_solution(self, rng):
        return rng.permutation(self.size).astype(np.int64)

    def key(self, sol):
        return float(qap_cost(np.asarray(sol, dtype=np.int64), self.A, self.B))

    def objective(self, sol):
        return self.key(sol), True

    def local_search(self, sol):
        p = best_improvement(np.asarray(sol, dtype=np.int64), self.A, self.B)
        return p, self.key(p)

    def perturb(self, sol, strength, rng):
        p = sol.copy()
        for _ in range(max(1, int(strength))):
            i, j = rng.choice(self.size, size=2, replace=False)
            p[i], p[j] = p[j], p[i]
        return p

    def crossover(self, a, b, rng):
        child = np.where(a == b, a, -1)
        free = np.flatnonzero(child < 0)
        if len(free):
            # locations not yet used, assigned at random to the free facilities
            used = np.zeros(self.size, dtype=bool)
            used[child[child >= 0]] = True
            child[free] = rng.permutation(np.flatnonzero(~used))
        return child.astype(np.int64)

    def distance(self, a, b):
        return hamming(a, b)

    def validate(self, sol):
        check_permutation(sol, self.size)
