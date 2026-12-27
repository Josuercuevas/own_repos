"""Capacitated vehicle routing problem (CVRPLIB conventions).

Distances are Euclidean rounded to the nearest integer and the number of routes is free, the
conventions of the Uchoa et al. (2017) set X used in the benchmark, so values are directly
comparable with CVRPLIB's best known solutions. The Augerat sets A, B, P are also shipped (unit
tests, design study); their CVRPLIB optima assume a fixed number of vehicles, so their reference
values are marked ``fixed_fleet`` in ``data/bks.csv`` and are not comparable with this model.

Representation: a "giant tour" (permutation of the customers) decoded by the optimal split
procedure of Prins (2004): the best partition of the sequence into consecutive feasible routes.

Local search on the decoded routes (granular neighbourhoods, K nearest customers, first
improvement): relocate (before/after a neighbour or to a new route), swap, intra-route 2-opt and
inter-route 2-opt*. The improved routes are concatenated into a new giant tour; because the split
is optimal for its sequence, the re-decoded cost is never higher than that of the routes
(Lamarckian learning, as in Prins 2004).

Kick: random insert moves on the giant tour. Crossover: OX on giant tours (Prins 2004).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from ..instances import read_tsplib
from .base import Problem, Reference, check_permutation, insert_moves, order_crossover

EPS = 1e-9


@njit(cache=True)
def split(giant, D, q, Q):
    """Optimal split (Prins 2004). ``giant`` holds node ids (1..N-1). Returns (cost, pred) where
    the routes are giant[pred[j]:j] for the chain of predecessors ending at len(giant)."""
    n = giant.shape[0]
    V = np.full(n + 1, np.inf)
    pred = np.zeros(n + 1, np.int64)
    V[0] = 0.0
    for i in range(1, n + 1):
        load, cost = 0.0, 0.0
        j = i
        while j <= n:
            c = giant[j - 1]
            load += q[c]
            if load > Q:
                break
            if j == i:
                cost = D[0, c] + D[c, 0]
            else:
                prev = giant[j - 2]
                cost += D[prev, c] + D[c, 0] - D[prev, 0]
            if V[i - 1] + cost < V[j] - EPS:
                V[j] = V[i - 1] + cost
                pred[j] = i - 1
            j += 1
    return V[n], pred


@njit(cache=True)
def _refresh(r, rt, ln, rid, idx, load, cum, q):
    s = 0.0
    for k in range(ln[r]):
        c = rt[r, k]
        rid[c] = r
        idx[c] = k
        s += q[c]
        cum[c] = s
    load[r] = s


@njit(cache=True)
def _prev(c, rt, rid, idx):
    k = idx[c]
    return 0 if k == 0 else rt[rid[c], k - 1]


@njit(cache=True)
def _next(c, rt, ln, rid, idx):
    r = rid[c]
    k = idx[c]
    return 0 if k == ln[r] - 1 else rt[r, k + 1]


@njit(cache=True)
def _remove(r, k, rt, ln):
    for t in range(k, ln[r] - 1):
        rt[r, t] = rt[r, t + 1]
    ln[r] -= 1


@njit(cache=True)
def _insert(r, k, c, rt, ln):
    for t in range(ln[r], k, -1):
        rt[r, t] = rt[r, t - 1]
    rt[r, k] = c
    ln[r] += 1


@njit(cache=True)
def route_local_search(giant, D, q, Q, neigh):
    """Split ``giant``, improve the routes, return the new giant tour (node ids)."""
    n = giant.shape[0]
    N = D.shape[0]
    _, pred = split(giant, D, q, Q)
    # routes from the split
    bounds = []
    j = n
    while j > 0:
        bounds.append((pred[j], j))
        j = pred[j]
    nR = len(bounds) + 1  # one spare empty route
    rt = np.zeros((nR, n), np.int64)
    ln = np.zeros(nR, np.int64)
    rid = np.zeros(N, np.int64)
    idx = np.zeros(N, np.int64)
    cum = np.zeros(N)
    load = np.zeros(nR)
    r = 0
    for b in range(len(bounds) - 1, -1, -1):
        a, e = bounds[b]
        for k in range(a, e):
            rt[r, k - a] = giant[k]
        ln[r] = e - a
        _refresh(r, rt, ln, rid, idx, load, cum, q)
        r += 1
    K = neigh.shape[1]
    tmp = np.zeros(n, np.int64)
    tmp2 = np.zeros(n, np.int64)
    improved = True
    while improved:
        improved = False
        for u in range(1, N):
            ru = rid[u]
            pu = _prev(u, rt, rid, idx)
            nu = _next(u, rt, ln, rid, idx)
            rem_gain = D[pu, u] + D[u, nu] - D[pu, nu]  # saving when u is taken out
            moved = False
            # -- relocate u to an empty route
            if ln[ru] > 1:
                for e in range(nR):
                    if ln[e] == 0:
                        if D[0, u] + D[u, 0] - rem_gain < -EPS:
                            _remove(ru, idx[u], rt, ln)
                            _insert(e, 0, u, rt, ln)
                            _refresh(ru, rt, ln, rid, idx, load, cum, q)
                            _refresh(e, rt, ln, rid, idx, load, cum, q)
                            moved = True
                        break
            for kk in range(K):
                if moved:
                    break
                v = neigh[u, kk]
                rv = rid[v]
                pv = _prev(v, rt, rid, idx)
                nv = _next(v, rt, ln, rid, idx)
                same = rv == ru
                # -- relocate u after v, and u before v
                if same or load[rv] + q[u] <= Q + EPS:
                    for side in range(2):
                        if side == 0:
                            a, b = v, nv
                        else:
                            a, b = pv, v
                        if a == u or b == u:
                            continue
                        delta = D[a, u] + D[u, b] - D[a, b] - rem_gain
                        if delta < -EPS:
                            _remove(ru, idx[u], rt, ln)
                            if same:
                                _refresh(ru, rt, ln, rid, idx, load, cum, q)
                            pos = idx[v] + 1 if side == 0 else idx[v]
                            _insert(rv, pos, u, rt, ln)
                            _refresh(rv, rt, ln, rid, idx, load, cum, q)
                            if not same:
                                _refresh(ru, rt, ln, rid, idx, load, cum, q)
                            moved = True
                            break
                if moved:
                    break
                # -- swap u and v (not adjacent)
                if not (nu == v or nv == u):
                    if same or (load[ru] - q[u] + q[v] <= Q + EPS and load[rv] - q[v] + q[u] <= Q + EPS):
                        delta = (D[pu, v] + D[v, nu] - D[pu, u] - D[u, nu]
                                 + D[pv, u] + D[u, nv] - D[pv, v] - D[v, nv])
                        if delta < -EPS:
                            iu, iv = idx[u], idx[v]
                            rt[ru, iu] = v
                            rt[rv, iv] = u
                            _refresh(ru, rt, ln, rid, idx, load, cum, q)
                            if not same:
                                _refresh(rv, rt, ln, rid, idx, load, cum, q)
                            moved = True
                            break
                if same:
                    # -- 2-opt inside the route: edges (x, nx), (y, ny) -> (x, y), (nx, ny)
                    x, y = (u, v) if idx[u] < idx[v] else (v, u)
                    nx = _next(x, rt, ln, rid, idx)
                    ny = _next(y, rt, ln, rid, idx)
                    if nx != y:
                        delta = D[x, y] + D[nx, ny] - D[x, nx] - D[y, ny]
                        if delta < -EPS:
                            i0, i1 = idx[x] + 1, idx[y]
                            while i0 < i1:
                                t = rt[ru, i0]
                                rt[ru, i0] = rt[ru, i1]
                                rt[ru, i1] = t
                                i0 += 1
                                i1 -= 1
                            _refresh(ru, rt, ln, rid, idx, load, cum, q)
                            moved = True
                            break
                else:
                    # -- 2-opt*: (u, nu), (v, nv) -> (u, nv), (v, nu): exchange the route tails
                    lu = cum[u] + (load[rv] - cum[v])
                    lv = cum[v] + (load[ru] - cum[u])
                    if lu <= Q + EPS and lv <= Q + EPS:
                        delta = D[u, nv] + D[v, nu] - D[u, nu] - D[v, nv]
                        if delta < -EPS:
                            iu, iv = idx[u], idx[v]
                            m1 = 0
                            for t in range(iu + 1):
                                tmp[m1] = rt[ru, t]
                                m1 += 1
                            for t in range(iv + 1, ln[rv]):
                                tmp[m1] = rt[rv, t]
                                m1 += 1
                            m2 = 0
                            for t in range(iv + 1):
                                tmp2[m2] = rt[rv, t]
                                m2 += 1
                            for t in range(iu + 1, ln[ru]):
                                tmp2[m2] = rt[ru, t]
                                m2 += 1
                            for t in range(m1):
                                rt[ru, t] = tmp[t]
                            for t in range(m2):
                                rt[rv, t] = tmp2[t]
                            ln[ru] = m1
                            ln[rv] = m2
                            _refresh(ru, rt, ln, rid, idx, load, cum, q)
                            _refresh(rv, rt, ln, rid, idx, load, cum, q)
                            moved = True
                            break
            if moved:
                improved = True
    out = np.empty(n, np.int64)
    m = 0
    for r in range(nR):
        for k in range(ln[r]):
            out[m] = rt[r, k]
            m += 1
    return out


@njit(cache=True)
def _neighbour_lists(D, K):
    N = D.shape[0]
    K = min(K, N - 2)
    out = np.empty((N, K), np.int64)
    for i in range(1, N):
        order = np.argsort(D[i], kind="mergesort")
        m = 0
        for j in order:
            if j != i and j != 0:
                out[i, m] = j
                m += 1
                if m == K:
                    break
    out[0, :] = 0
    return out


class CVRP(Problem):
    kind = "cvrp"
    sense = "min"
    # free fleet, as in set X: a feasible value below a proven optimum can only be a bug
    # (Augerat references have status "fixed_fleet" and are never checked)
    reference_comparable = True

    def __init__(self, name: str, path, reference: Reference = Reference(None), neighbours: int = 15):
        data = read_tsplib(path)
        coords, demand, depot = data["coords"], data["demand"], data["depot"]
        order = np.r_[depot, np.delete(np.arange(len(coords)), depot)]  # depot first
        self.name = name
        self.coords = coords[order]
        self.q = demand[order].astype(np.float64)
        self.Q = float(data["capacity"])
        d = self.coords[:, None, :] - self.coords[None, :, :]
        self.D = np.floor(np.sqrt((d ** 2).sum(-1)) + 0.5)
        self.size = len(self.coords) - 1
        self.reference = reference
        self.neigh = _neighbour_lists(self.D, neighbours)
        if self.q[0] != 0 or np.any(self.q[1:] > self.Q):
            raise ValueError(f"{name}: invalid demands")

    # a solution is a permutation of 0..n-1; customer c is node c + 1
    def random_solution(self, rng):
        return rng.permutation(self.size).astype(np.int64)

    def key(self, sol):
        return float(split(np.asarray(sol, dtype=np.int64) + 1, self.D, self.q, self.Q)[0])

    def objective(self, sol):
        return self.key(sol), True

    def routes(self, sol):
        giant = np.asarray(sol, dtype=np.int64) + 1
        _, pred = split(giant, self.D, self.q, self.Q)
        out, j = [], len(giant)
        while j > 0:
            out.append(giant[pred[j]:j].tolist())
            j = pred[j]
        return out[::-1]

    def local_search(self, sol):
        giant = route_local_search(np.asarray(sol, dtype=np.int64) + 1, self.D, self.q, self.Q, self.neigh)
        s = giant - 1
        return s, self.key(s)

    def perturb(self, sol, strength, rng):
        return insert_moves(sol, max(1, int(strength)), rng)

    def crossover(self, a, b, rng):
        return order_crossover(a, b, rng)

    def validate(self, sol):
        check_permutation(sol, self.size)
