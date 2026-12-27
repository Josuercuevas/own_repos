"""Team orienteering problem (Chao, Golden & Wasil 1996 instances).

m paths from the start point (first point of the file) to the end point (last point), each of
length at most tmax (Euclidean, real-valued), visit customers to maximise the collected score.

Representation: a permutation of ``nc + m`` tokens. Tokens ``0..nc-1`` are customers (customer
t is point t + 1) and tokens ``nc..nc+m-1`` are separators: the customers before the first
separator form path 1, those between the first and second separators path 2, and so on; tokens
after the m-th separator are unvisited. Every permutation is a solution; paths longer than tmax
make it infeasible.

Search key (see ``problems.base``): -score if feasible, else ``total_score + 1 + excess``.

Local search (deterministic): (1) repair: drop the customer with the lowest score per saved
distance until each path fits; then repeat until nothing changes: (2) 2-opt on every path,
(3) greedy insertion of unvisited customers (largest score / added distance first),
(4) replacement of a visited customer by an unvisited one with a higher score when the path
stays feasible. This follows the ILS components of Vansteenwegen et al. (2009) in a simplified
form. Kick: random insert moves on the token permutation. Recombination: path-based crossover.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from ..instances import read_top
from .base import Problem, Reference, check_permutation, insert_moves, order_crossover

EPS = 1e-9


@njit(cache=True)
def _decode(tokens, nc, m, rt, ln):
    """Fill rt (m x nc, point ids) / ln from tokens; returns a mask of visited customer tokens."""
    visited = np.zeros(nc, np.bool_)
    for r in range(m):
        ln[r] = 0
    r = 0
    for t in tokens:
        if t >= nc:
            r += 1
            if r == m:
                break
        else:
            rt[r, ln[r]] = t + 1
            ln[r] += 1
            visited[t] = True
    return visited


@njit(cache=True)
def _path_len(r, rt, ln, D, s, e):
    if ln[r] == 0:
        return D[s, e]
    x = D[s, rt[r, 0]] + D[rt[r, ln[r] - 1], e]
    for k in range(ln[r] - 1):
        x += D[rt[r, k], rt[r, k + 1]]
    return x


@njit(cache=True)
def top_key(tokens, D, score, m, tmax):
    N = D.shape[0]
    nc = N - 2
    rt = np.zeros((m, nc), np.int64)
    ln = np.zeros(m, np.int64)
    _decode(tokens, nc, m, rt, ln)
    prof, excess = 0.0, 0.0
    for r in range(m):
        L = _path_len(r, rt, ln, D, 0, N - 1)
        if L > tmax + EPS:
            excess += L - tmax
        for k in range(ln[r]):
            prof += score[rt[r, k]]
    if excess > 0:
        return score.sum() + 1.0 + excess
    return -prof


@njit(cache=True)
def _node(r, k, rt, ln, s, e):
    """Node at position k of path r with the start at k=-1 and the end at k=ln[r]."""
    if k < 0:
        return s
    if k >= ln[r]:
        return e
    return rt[r, k]


@njit(cache=True)
def top_local_search(tokens, D, score, m, tmax):
    N = D.shape[0]
    nc = N - 2
    s, e = 0, N - 1
    rt = np.zeros((m, nc), np.int64)
    ln = np.zeros(m, np.int64)
    visited = _decode(tokens, nc, m, rt, ln)
    length = np.zeros(m)
    for r in range(m):
        length[r] = _path_len(r, rt, ln, D, s, e)
    # (1) repair
    for r in range(m):
        while length[r] > tmax + EPS and ln[r] > 0:
            best, bk = np.inf, -1
            for k in range(ln[r]):
                a, c, b = _node(r, k - 1, rt, ln, s, e), rt[r, k], _node(r, k + 1, rt, ln, s, e)
                saving = D[a, c] + D[c, b] - D[a, b]
                ratio = score[c] / saving if saving > EPS else np.inf
                if ratio < best:
                    best, bk = ratio, k
            c = rt[r, bk]
            visited[c - 1] = False
            for t in range(bk, ln[r] - 1):
                rt[r, t] = rt[r, t + 1]
            ln[r] -= 1
            length[r] = _path_len(r, rt, ln, D, s, e)
    changed = True
    while changed:
        changed = False
        # (2) 2-opt on each path (endpoints fixed)
        for r in range(m):
            imp = True
            while imp:
                imp = False
                for i in range(-1, ln[r] - 1):
                    a, b = _node(r, i, rt, ln, s, e), _node(r, i + 1, rt, ln, s, e)
                    for j in range(i + 2, ln[r]):
                        c, d = rt[r, j], _node(r, j + 1, rt, ln, s, e)
                        delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                        if delta < -EPS:
                            lo, hi = i + 1, j
                            while lo < hi:
                                tmp = rt[r, lo]
                                rt[r, lo] = rt[r, hi]
                                rt[r, hi] = tmp
                                lo += 1
                                hi -= 1
                            length[r] += delta
                            imp = True
                            break
                    if imp:
                        break
        # (3) greedy insertion
        while True:
            best, bc, br, bk, badd = -1.0, -1, -1, -1, 0.0
            for c in range(1, N - 1):
                if visited[c - 1] or score[c] <= 0:
                    continue
                for r in range(m):
                    for k in range(ln[r] + 1):  # insert before position k
                        a, b = _node(r, k - 1, rt, ln, s, e), _node(r, k, rt, ln, s, e)
                        add = D[a, c] + D[c, b] - D[a, b]
                        if length[r] + add <= tmax + EPS:
                            ratio = score[c] / add if add > EPS else 1e18
                            if ratio > best:
                                best, bc, br, bk, badd = ratio, c, r, k, add
            if bc < 0:
                break
            for t in range(ln[br], bk, -1):
                rt[br, t] = rt[br, t - 1]
            rt[br, bk] = bc
            ln[br] += 1
            length[br] += badd
            visited[bc - 1] = True
            changed = True
        # (4) replace a visited customer by a better unvisited one
        done = False
        for c in range(1, N - 1):
            if done:
                break
            if visited[c - 1]:
                continue
            for r in range(m):
                if done:
                    break
                for k in range(ln[r]):
                    v = rt[r, k]
                    if score[v] >= score[c]:
                        continue
                    a, b = _node(r, k - 1, rt, ln, s, e), _node(r, k + 1, rt, ln, s, e)
                    base = length[r] - (D[a, v] + D[v, b] - D[a, b])
                    # best position for c in path r without v
                    bestadd, bpos = np.inf, -1
                    for p in range(ln[r]):  # insert before original position p (p != k)
                        if p == k:
                            continue
                        x = _node(r, p - 1, rt, ln, s, e)
                        if p - 1 == k:
                            x = a
                        y = rt[r, p]
                        add = D[x, c] + D[c, y] - D[x, y]
                        if add < bestadd:
                            bestadd, bpos = add, p
                    xl = a if k == ln[r] - 1 else rt[r, ln[r] - 1]
                    add_end = D[xl, c] + D[c, e] - D[xl, e]
                    if add_end < bestadd:
                        bestadd, bpos = add_end, ln[r]
                    if base + bestadd <= tmax + EPS:
                        # remove v, then insert c
                        new = np.empty(ln[r], np.int64)
                        q = 0
                        for p in range(ln[r] + 1):
                            if p == bpos:
                                new[q] = c
                                q += 1
                            if p < ln[r] and p != k:
                                new[q] = rt[r, p]
                                q += 1
                        for p in range(ln[r]):
                            rt[r, p] = new[p]
                        length[r] = _path_len(r, rt, ln, D, s, e)
                        visited[v - 1] = False
                        visited[c - 1] = True
                        done = True
                        changed = True
                        break
    # encode
    out = np.empty(nc + m, np.int64)
    q = 0
    for r in range(m):
        for k in range(ln[r]):
            out[q] = rt[r, k] - 1
            q += 1
        out[q] = nc + r
        q += 1
    order = np.argsort(-score[1:N - 1], kind="mergesort")
    for t in order:
        if not visited[t]:
            out[q] = t
            q += 1
    return out


class TOP(Problem):
    kind = "top"
    sense = "max"
    reference_comparable = False  # best known values from heuristics, real-valued distances

    def __init__(self, name: str, path, reference: Reference = Reference(None)):
        data = read_top(path)
        self.name = name
        self.coords = data["coords"]
        self.score = data["score"].astype(np.float64)
        self.m = int(data["paths"])
        self.tmax = float(data["tmax"])
        d = self.coords[:, None, :] - self.coords[None, :, :]
        self.D = np.sqrt((d ** 2).sum(-1))
        self.nc = len(self.coords) - 2
        self.size = self.nc
        self.reference = reference
        self.infeasible_offset = float(self.score.sum() + 1.0)

    def random_solution(self, rng):
        return rng.permutation(self.nc + self.m).astype(np.int64)

    def key(self, sol):
        return float(top_key(np.asarray(sol, dtype=np.int64), self.D, self.score, self.m, self.tmax))

    def paths(self, sol):
        out, cur = [], []
        for t in sol:
            if t >= self.nc:
                out.append(cur)
                cur = []
                if len(out) == self.m:
                    break
            else:
                cur.append(int(t) + 1)
        return out

    def objective(self, sol):
        k = self.key(sol)
        if k <= 0:
            return -k, True
        return float(sum(self.score[c] for p in self.paths(sol) for c in p)), False

    def local_search(self, sol):
        t = top_local_search(np.asarray(sol, dtype=np.int64), self.D, self.score, self.m, self.tmax)
        return t, self.key(t)

    def perturb(self, sol, strength, rng):
        return insert_moves(sol, max(1, int(strength)), rng)

    def _token_paths(self, sol):
        out, cur = [], []
        for t in sol:
            if t >= self.nc:
                out.append(cur)
                cur = []
                if len(out) == self.m:
                    break
            else:
                cur.append(int(t))
        return out

    def crossover(self, a, b, rng):
        """Path-based crossover: each path of ``a`` is inherited with probability 1/2, the other
        slots take the paths of ``b`` (in random order) without the customers already used; the
        remaining customers are unvisited, in random order (local search inserts them)."""
        pa, pb = self._token_paths(a), self._token_paths(b)
        take = rng.random(self.m) < 0.5
        child = [p for p, t in zip(pa, take) if t]
        used = {c for p in child for c in p}
        for i in rng.permutation(len(pb)):
            if len(child) == self.m:
                break
            q = [c for c in pb[i] if c not in used]
            used.update(q)
            child.append(q)
        while len(child) < self.m:
            child.append([])
        tokens = []
        for k, p in enumerate(child):
            tokens += p
            tokens.append(self.nc + k)
        rest = np.array([c for c in range(self.nc) if c not in used], dtype=np.int64)
        tokens += list(rng.permutation(rest))
        return np.asarray(tokens, dtype=np.int64)

    def validate(self, sol):
        check_permutation(sol, self.nc + self.m)
