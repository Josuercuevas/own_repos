"""Permutation flow-shop scheduling problem, makespan criterion (Taillard 1993 instances).

n jobs are processed on m machines in the same order (a permutation); P[i, j] is the processing
time of job j on machine i. The objective is the completion time of the last job (makespan).

Local search: insertion neighbourhood with Taillard's (1990) acceleration: every job, in the
order of the sequence at the start of a pass, is removed and reinserted at its best position;
passes repeat until no move improves (the local search of the iterated greedy algorithm of Ruiz &
Stuetzle 2007, made deterministic). Kick: random insert moves. Recombination: order crossover.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .base import Problem, Reference, check_permutation, insert_moves, order_crossover


@njit(cache=True)
def makespan(perm, P):
    m = P.shape[0]
    C = np.zeros(m)
    for t in range(perm.shape[0]):
        j = perm[t]
        C[0] += P[0, j]
        for i in range(1, m):
            C[i] = max(C[i], C[i - 1]) + P[i, j]
    return C[m - 1]


@njit(cache=True)
def best_insertion(seq, k, job, P):
    """Best position (0..k) to insert ``job`` into ``seq[:k]`` and the resulting makespan
    (Taillard 1990): heads e, tails q and the completion times f of the inserted job."""
    m = P.shape[0]
    e = np.zeros((k + 1, m))
    for t in range(1, k + 1):
        jj = seq[t - 1]
        for i in range(m):
            a = e[t - 1, i]
            if i > 0 and e[t, i - 1] > a:
                a = e[t, i - 1]
            e[t, i] = a + P[i, jj]
    q = np.zeros((k + 2, m))
    for t in range(k, 0, -1):
        jj = seq[t - 1]
        for i in range(m - 1, -1, -1):
            a = q[t + 1, i]
            if i < m - 1 and q[t, i + 1] > a:
                a = q[t, i + 1]
            q[t, i] = a + P[i, jj]
    best_pos, best_c = 0, np.inf
    f = np.zeros(m)
    for pos in range(k + 1):
        c = 0.0
        for i in range(m):
            a = e[pos, i]
            if i > 0 and f[i - 1] > a:
                a = f[i - 1]
            f[i] = a + P[i, job]
            v = f[i] + q[pos + 1, i]
            if v > c:
                c = v
        if c < best_c:
            best_c, best_pos = c, pos
    return best_pos, best_c


@njit(cache=True)
def insertion_local_search(perm, P):
    n = perm.shape[0]
    cur = perm.copy()
    best = makespan(cur, P)
    seq = np.empty(n, dtype=np.int64)
    improved = True
    while improved:
        improved = False
        order = cur.copy()
        for t in range(n):
            job = order[t]
            k = 0
            for s in range(n):
                if cur[s] != job:
                    seq[k] = cur[s]
                    k += 1
            pos, c = best_insertion(seq, n - 1, job, P)
            if c < best - 1e-9:
                best = c
                improved = True
                w = 0
                for s in range(n):
                    if s == pos:
                        cur[s] = job
                    else:
                        cur[s] = seq[w]
                        w += 1
    return cur


class PFSP(Problem):
    kind = "pfsp"
    sense = "min"

    def __init__(self, name: str, P: np.ndarray, reference: Reference = Reference(None)):
        self.name = name
        self.P = np.ascontiguousarray(P, dtype=np.float64)  # machines x jobs
        self.m, self.size = self.P.shape
        self.reference = reference

    def random_solution(self, rng):
        return rng.permutation(self.size).astype(np.int64)

    def key(self, sol):
        return float(makespan(np.asarray(sol, dtype=np.int64), self.P))

    def objective(self, sol):
        return self.key(sol), True

    def local_search(self, sol):
        p = insertion_local_search(np.asarray(sol, dtype=np.int64), self.P)
        return p, self.key(p)

    def perturb(self, sol, strength, rng):
        return insert_moves(sol, max(1, int(strength)), rng)

    def crossover(self, a, b, rng):
        return order_crossover(a, b, rng)

    def validate(self, sol):
        check_permutation(sol, self.size)
