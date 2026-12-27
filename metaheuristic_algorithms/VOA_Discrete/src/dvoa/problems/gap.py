"""Generalised assignment problem (OR-Library gap1-12 and gapa-gapd; Yagiura's C/D/E sets).

A solution assigns every job j to one agent ``sol[j]``. Agent i has capacity b[i]; job j uses
r[i, j] of it and contributes c[i, j] to the objective (minimised for gapa-d / Yagiura sets,
maximised for gap1-12, as OR-Library states).

Search key (lexicographic, see ``problems.base``):
    feasible:   sign * sum_j c[sol[j], j]
    infeasible: OFFSET + W * overload + sign * sum_j c[sol[j], j]
with overload = sum_i max(0, load_i - b_i) (integer, >= 1 when infeasible),
OFFSET > |any objective value| and W = 2 * OFFSET, so every feasible solution ranks before every
infeasible one, and among infeasible ones less overload ranks first.

Local search: shift (move one job) and swap (exchange the agents of two jobs) neighbourhoods,
best improvement over the shift neighbourhood, then over the swap neighbourhood, until neither
improves (as in Yagiura, Ibaraki & Glover 2004 without the ejection chains).
Construction: jobs in random order, each to the best agent with enough remaining capacity
(cheapest cost per unit of resource), else to the agent with the most remaining capacity.
Kick: random shifts. Crossover: uniform (Chu & Beasley 1997).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .base import hamming, Problem, Reference


@njit(cache=True)
def _key(sol, C, R, cap, sign, offset):
    m, n = C.shape
    load = np.zeros(m)
    obj = 0.0
    for j in range(n):
        load[sol[j]] += R[sol[j], j]
        obj += C[sol[j], j]
    over = 0.0
    for i in range(m):
        if load[i] > cap[i]:
            over += load[i] - cap[i]
    if over > 0:
        return offset + 2.0 * offset * over + sign * obj
    return sign * obj


@njit(cache=True)
def _local_search(sol0, C, R, cap, sign, offset):
    m, n = C.shape
    sol = sol0.copy()
    load = np.zeros(m)
    for j in range(n):
        load[sol[j]] += R[sol[j], j]
    W = 2.0 * offset

    def over(x, i):
        return x - cap[i] if x > cap[i] else 0.0

    while True:
        improved = False
        # --- shift: best move of one job to another agent
        best, bj, bi = -1e-9, -1, -1
        for j in range(n):
            a = sol[j]
            la = load[a]
            base_a = over(la, a)
            new_a = over(la - R[a, j], a)
            for i in range(m):
                if i == a:
                    continue
                d_over = (new_a - base_a) + (over(load[i] + R[i, j], i) - over(load[i], i))
                d = W * d_over + sign * (C[i, j] - C[a, j])
                if d < best:
                    best, bj, bi = d, j, i
        if bj >= 0:
            a = sol[bj]
            load[a] -= R[a, bj]
            load[bi] += R[bi, bj]
            sol[bj] = bi
            improved = True
        else:
            # --- swap: best exchange of the agents of two jobs
            best, bj, bk = -1e-9, -1, -1
            for j in range(n - 1):
                a = sol[j]
                for k in range(j + 1, n):
                    b = sol[k]
                    if a == b:
                        continue
                    na = load[a] - R[a, j] + R[a, k]
                    nb = load[b] - R[b, k] + R[b, j]
                    d_over = (over(na, a) - over(load[a], a)) + (over(nb, b) - over(load[b], b))
                    d = W * d_over + sign * (C[b, j] + C[a, k] - C[a, j] - C[b, k])
                    if d < best:
                        best, bj, bk = d, j, k
            if bj >= 0:
                a, b = sol[bj], sol[bk]
                load[a] += R[a, bk] - R[a, bj]
                load[b] += R[b, bj] - R[b, bk]
                sol[bj], sol[bk] = b, a
                improved = True
        if not improved:
            return sol


@njit(cache=True)
def _construct(order, C, R, cap, sign):
    m, n = C.shape
    sol = np.empty(n, np.int64)
    rem = cap.copy()
    for j in order:
        best, bi = np.inf, -1
        for i in range(m):
            if R[i, j] <= rem[i]:
                score = sign * C[i, j] / R[i, j]
                if score < best:
                    best, bi = score, i
        if bi < 0:  # no agent can take it: the one with the most remaining capacity
            bi = np.argmax(rem)
        sol[j] = bi
        rem[bi] -= R[bi, j]
    return sol


class GAP(Problem):
    kind = "gap"

    def __init__(self, name: str, cost: np.ndarray, resource: np.ndarray, capacity: np.ndarray,
                 sense: str, reference: Reference = Reference(None)):
        if sense not in ("min", "max"):
            raise ValueError("sense must be 'min' or 'max'")
        if np.any(resource <= 0):
            raise ValueError("resource requirements must be positive")
        self.name = name
        self.sense = sense
        self.C = np.ascontiguousarray(cost, dtype=np.float64)
        self.R = np.ascontiguousarray(resource, dtype=np.float64)
        self.cap = np.ascontiguousarray(capacity, dtype=np.float64)
        self.m, self.size = self.C.shape
        self.reference = reference
        self.infeasible_offset = float(np.abs(self.C).max(axis=0).sum() + 1.0)

    def random_solution(self, rng):
        return _construct(rng.permutation(self.size).astype(np.int64), self.C, self.R, self.cap, self.sign)

    def key(self, sol):
        return float(_key(np.asarray(sol, dtype=np.int64), self.C, self.R, self.cap, self.sign,
                          self.infeasible_offset))

    def loads(self, sol):
        return np.bincount(sol, weights=self.R[sol, np.arange(self.size)], minlength=self.m)

    def objective(self, sol):
        value = float(self.C[sol, np.arange(self.size)].sum())
        return value, bool(np.all(self.loads(sol) <= self.cap + 1e-9))

    def local_search(self, sol):
        s = _local_search(np.asarray(sol, dtype=np.int64), self.C, self.R, self.cap, self.sign,
                          self.infeasible_offset)
        return s, self.key(s)

    def perturb(self, sol, strength, rng):
        s = sol.copy()
        k = max(1, int(strength))
        jobs = rng.integers(self.size, size=k)
        shift = rng.integers(1, self.m, size=k)  # never the current agent
        for j, d in zip(jobs, shift):
            s[j] = (s[j] + d) % self.m
        return s

    def crossover(self, a, b, rng):
        return np.where(rng.random(self.size) < 0.5, a, b).astype(np.int64)

    def distance(self, a, b):
        return hamming(a, b)

    def validate(self, sol):
        if sol.shape != (self.size,) or sol.min() < 0 or sol.max() >= self.m:
            raise ValueError("not an assignment vector")
