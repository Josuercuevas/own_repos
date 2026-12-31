"""0-1 multidimensional knapsack problem (Chu & Beasley 1997 instances, OR-Library mknapcb1-9).

n items with profits p[j] and weights W[i, j] in m resources with capacities b[i]; choose items
of maximum total profit within every capacity. A solution is a 0/1 vector of length n.

Search key (see ``problems.base``): -profit if feasible, else ``OFFSET + overload``.
Local search (deterministic): items are ranked by the pseudo-utility
u_j = p_j / sum_i (W[i, j] / b[i]) (Chu & Beasley 1997 with unit surrogate weights scaled by the
capacities). (1) Repair: drop selected items in increasing u until feasible; (2) fill: add
unselected items in decreasing u when they fit; (3) swap: replace a selected item by an
unselected one of higher profit when the result fits (first improvement), then fill again;
repeat (3) until no swap improves. Initial solutions: items in random order, each added when it
fits. Kick: random bit flips. Recombination: uniform crossover.

Reference values are the optima of the LP relaxation (upper bounds), as in Chu & Beasley (1997):
the reported gap is the distance to that bound, so every gap is positive.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .base import Problem, Reference, hamming


@njit(cache=True)
def _overload(load, b):
    s = 0.0
    for i in range(b.shape[0]):
        if load[i] > b[i]:
            s += load[i] - b[i]
    return s


@njit(cache=True)
def mkp_key(x, p, W, b, offset):
    m, n = W.shape
    load = np.zeros(m)
    profit = 0.0
    for j in range(n):
        if x[j]:
            profit += p[j]
            for i in range(m):
                load[i] += W[i, j]
    ov = _overload(load, b)
    if ov > 0:
        return offset + ov
    return -profit


@njit(cache=True)
def _fits(load, W, b, j, drop):
    for i in range(b.shape[0]):
        v = load[i] + W[i, j]
        if drop >= 0:
            v -= W[i, drop]
        if v > b[i]:
            return False
    return True


@njit(cache=True)
def mkp_local_search(x0, p, W, b, order):
    """``order``: items by decreasing pseudo-utility."""
    m, n = W.shape
    x = x0.copy()
    load = np.zeros(m)
    for j in range(n):
        if x[j]:
            for i in range(m):
                load[i] += W[i, j]
    # (1) repair: drop the selected items of lowest utility until feasible
    t = n - 1
    while _overload(load, b) > 0 and t >= 0:
        j = order[t]
        if x[j]:
            x[j] = 0
            for i in range(m):
                load[i] -= W[i, j]
        t -= 1
    improved = True
    while improved:
        # (2) fill
        for t in range(n):
            j = order[t]
            if not x[j] and _fits(load, W, b, j, -1):
                x[j] = 1
                for i in range(m):
                    load[i] += W[i, j]
        # (3) one improving swap (lowest-utility selected item first)
        improved = False
        for t in range(n - 1, -1, -1):
            out = order[t]
            if not x[out]:
                continue
            for s in range(n):
                inn = order[s]
                if x[inn] or p[inn] <= p[out]:
                    continue
                if _fits(load, W, b, inn, out):
                    x[out] = 0
                    x[inn] = 1
                    for i in range(m):
                        load[i] += W[i, inn] - W[i, out]
                    improved = True
                    break
            if improved:
                break
    return x


class MKP(Problem):
    kind = "mkp"
    sense = "max"

    def __init__(self, name: str, profit: np.ndarray, weights: np.ndarray, capacity: np.ndarray,
                 reference: Reference = Reference(None)):
        self.name = name
        self.p = np.ascontiguousarray(profit, dtype=np.float64)
        self.W = np.ascontiguousarray(weights, dtype=np.float64)   # resources x items
        self.b = np.ascontiguousarray(capacity, dtype=np.float64)
        self.m, self.size = self.W.shape
        self.reference = reference
        self.infeasible_offset = float(self.p.sum() + 1.0)
        u = self.p / (self.W / self.b[:, None]).sum(axis=0)
        self.order = np.argsort(-u, kind="stable").astype(np.int64)

    def random_solution(self, rng):
        """Items in random order, each added when it fits (a random feasible maximal packing)."""
        x = np.zeros(self.size, dtype=np.int64)
        load = np.zeros(self.m)
        for j in rng.permutation(self.size):
            if np.all(load + self.W[:, j] <= self.b):
                x[j] = 1
                load += self.W[:, j]
        return x

    def key(self, sol):
        return float(mkp_key(np.asarray(sol, dtype=np.int64), self.p, self.W, self.b, self.infeasible_offset))

    def objective(self, sol):
        k = self.key(sol)
        if k <= 0:
            return -k, True
        return float(self.p[np.asarray(sol, dtype=bool)].sum()), False

    def local_search(self, sol):
        x = mkp_local_search(np.asarray(sol, dtype=np.int64), self.p, self.W, self.b, self.order)
        return x, self.key(x)

    def perturb(self, sol, strength, rng):
        x = sol.copy()
        idx = rng.choice(self.size, size=min(self.size, max(1, int(strength))), replace=False)
        x[idx] = 1 - x[idx]
        return x

    def crossover(self, a, b, rng):
        return np.where(rng.random(self.size) < 0.5, a, b).astype(np.int64)

    def distance(self, a, b):
        return hamming(a, b)

    def validate(self, sol):
        if sol.shape != (self.size,) or not np.isin(sol, (0, 1)).all():
            raise ValueError("not a 0/1 vector")
