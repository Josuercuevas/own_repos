"""Symmetric TSP (TSPLIB).

Distances follow the TSPLIB conventions exactly (nint for EUC_2D, pseudo-Euclidean for ATT,
ceiling for CEIL_2D), so tour lengths are integers and comparable with the published optima.

Local search: 2-opt and Or-opt (segments of 1-3 cities, both orientations) with K-nearest
neighbour candidate lists and don't-look bits (Bentley 1992; Johnson & McGeoch 1997). The result
is 2-opt optimal with respect to the candidate lists (the gain criterion used to stop scanning a
list is exact for 2-opt). For Or-opt the same pruning is a heuristic: some improving relocations
whose new edges are both long are not examined.
Kick: segment-swap ("double bridge") with segments of bounded length.
Recombination: distance-preserving crossover (DPX; Freisleben & Merz 1996).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit

from ..instances import read_tsplib, tsplib_distance
from .base import Problem, Reference, check_permutation, order_crossover

EPS = 1e-9


@njit(cache=True)
def tour_length(tour, D):
    n = tour.shape[0]
    s = 0.0
    for i in range(n - 1):
        s += D[tour[i], tour[i + 1]]
    return s + D[tour[n - 1], tour[0]]


@njit(cache=True)
def _reverse(t, pos, i, j):
    """Reverse the cyclic path t[i..j] (forward from position i to j). Reverses the complement
    instead when that is shorter; both give the same cycle."""
    n = t.shape[0]
    length = (j - i) % n + 1
    if 2 * length > n:  # reverse the complement t[j+1 .. i-1]
        i, j = (j + 1) % n, (i - 1) % n
        length = n - length
    for _ in range(length // 2):
        a, b = t[i], t[j]
        t[i], t[j] = b, a
        pos[b], pos[a] = i, j
        i = (i + 1) % n
        j = (j - 1) % n


@njit(cache=True)
def _push(queue, inq, head_tail, c):
    if not inq[c]:
        n = queue.shape[0]
        queue[head_tail[1] % n] = c
        head_tail[1] += 1
        inq[c] = True


@njit(cache=True)
def _move_segment(t, pos, s, L, c, rev):
    """Or-opt: move the L cities starting at position s (forward) so that they follow city c,
    reversed if ``rev``. Rebuilds the array (O(n)); called only for improving moves."""
    n = t.shape[0]
    seg = np.empty(L, np.int64)
    for k in range(L):
        seg[k] = t[(s + k) % n]
    out = np.empty(n, np.int64)
    m = 0
    start = (s + L) % n  # walk the rest of the tour starting after the segment
    for k in range(n - L):
        city = t[(start + k) % n]
        out[m] = city
        m += 1
        if city == c:
            for q in range(L):
                out[m] = seg[L - 1 - q] if rev else seg[q]
                m += 1
    for k in range(n):
        t[k] = out[k]
        pos[out[k]] = k


@njit(cache=True)
def two_opt_or_opt(tour, D, neigh):
    """Local search to a 2-opt + Or-opt local optimum (w.r.t. the candidate lists)."""
    n = tour.shape[0]
    t = tour.copy()
    if n < 5:
        return t
    pos = np.empty(n, np.int64)
    for i in range(n):
        pos[t[i]] = i
    queue = np.empty(n, np.int64)
    inq = np.zeros(n, np.bool_)
    ht = np.zeros(2, np.int64)  # head, tail counters
    for i in range(n):
        _push(queue, inq, ht, t[i])
    K = neigh.shape[1]
    while ht[0] < ht[1]:
        a = queue[ht[0] % n]
        ht[0] += 1
        inq[a] = False
        improved = False
        # --- 2-opt, successor and predecessor variants
        for direction in range(2):
            if improved:
                break
            ia = pos[a]
            if direction == 0:
                b = t[(ia + 1) % n]
            else:
                b = t[(ia - 1) % n]
            dab = D[a, b]
            for k in range(K):
                c = neigh[a, k]
                dac = D[a, c]
                if dac >= dab - EPS:
                    break
                ic = pos[c]
                if direction == 0:
                    d = t[(ic + 1) % n]
                else:
                    d = t[(ic - 1) % n]
                if c == b or d == a:
                    continue
                delta = dac + D[b, d] - dab - D[c, d]
                if delta < -EPS:
                    if direction == 0:
                        _reverse(t, pos, (ia + 1) % n, ic)       # a c ... b d
                    else:
                        _reverse(t, pos, ia, (ic - 1) % n)       # b d ... a c (mirrored)
                    for x in (a, b, c, d):
                        _push(queue, inq, ht, x)
                    improved = True
                    break
        if improved:
            continue
        # --- Or-opt: segment of length L starting at a (forward), moved next to a neighbour
        for L in range(1, 4):
            if improved or L > n - 3:
                break
            s = pos[a]
            e = t[(s + L - 1) % n]
            p = t[(s - 1) % n]
            nx = t[(s + L) % n]
            remove_gain = D[p, a] + D[e, nx] - D[p, nx]
            if remove_gain <= EPS:
                continue
            for endpoint in range(2):
                if improved:
                    break
                x = a if endpoint == 0 else e
                for k in range(K):
                    c = neigh[x, k]
                    if D[x, c] >= remove_gain - EPS:
                        break
                    # c must not be inside the segment
                    if (pos[c] - s) % n < L:
                        continue
                    for side in range(2):  # insert between (c, succ c) or (pred c, c)
                        if side == 0:
                            u, v = c, t[(pos[c] + 1) % n]
                        else:
                            u, v = t[(pos[c] - 1) % n], c
                        if (pos[v] - s) % n < L or (pos[u] - s) % n < L:
                            continue
                        if u == p and v == nx:
                            continue
                        add_fwd = D[u, a] + D[e, v] - D[u, v]
                        add_rev = D[u, e] + D[a, v] - D[u, v]
                        if add_fwd <= add_rev:
                            delta, rev = add_fwd - remove_gain, False
                        else:
                            delta, rev = add_rev - remove_gain, True
                        if delta < -EPS:
                            _move_segment(t, pos, s, L, u, rev)
                            for y in (a, e, p, nx, u, v):
                                _push(queue, inq, ht, y)
                            improved = True
                            break
                    if improved:
                        break
        if improved:
            _push(queue, inq, ht, a)
    return t


@njit(cache=True)
def _neighbour_lists(D, K):
    n = D.shape[0]
    K = min(K, n - 1)
    out = np.empty((n, K), np.int64)
    for i in range(n):
        order = np.argsort(D[i], kind="mergesort")
        m = 0
        for j in order:
            if j != i:
                out[i, m] = j
                m += 1
                if m == K:
                    break
    return out


@njit(cache=True)
def dpx(a, b, D, start):
    """Distance-preserving crossover (Freisleben & Merz 1996): keep the edges common to both
    parent tours (they form fragments), then join the fragments greedily, each time to the
    nearest free fragment end, avoiding edges of either parent when an alternative exists.
    ``start`` picks the first fragment (the only random choice)."""
    n = a.shape[0]
    an = np.empty(n, dtype=np.int64)
    ap = np.empty(n, dtype=np.int64)
    bn = np.empty(n, dtype=np.int64)
    bp = np.empty(n, dtype=np.int64)
    for i in range(n):
        an[a[i]] = a[(i + 1) % n]
        ap[a[i]] = a[i - 1]
        bn[b[i]] = b[(i + 1) % n]
        bp[b[i]] = b[i - 1]
    # rotate a so that it starts right after an edge absent from b
    first = -1
    for i in range(n):
        u = a[i - 1]
        v = a[i]
        if bn[u] != v and bp[u] != v:
            first = i
            break
    if first < 0:
        return a.copy()
    # fragments: maximal runs of a joined by common edges
    fs = np.empty(n, dtype=np.int64)   # fragment start position in r
    fe = np.empty(n, dtype=np.int64)   # fragment end position (inclusive)
    r = np.empty(n, dtype=np.int64)
    for i in range(n):
        r[i] = a[(first + i) % n]
    nf = 0
    fs[0] = 0
    for i in range(1, n):
        u = r[i - 1]
        v = r[i]
        if bn[u] != v and bp[u] != v:
            fe[nf] = i - 1
            nf += 1
            fs[nf] = i
    fe[nf] = n - 1
    nf += 1
    used = np.zeros(nf, dtype=np.bool_)
    child = np.empty(n, dtype=np.int64)
    k = 0
    f = start % nf
    used[f] = True
    for i in range(fs[f], fe[f] + 1):
        child[k] = r[i]
        k += 1
    for _ in range(nf - 1):
        cur = child[k - 1]
        best = -1
        best_rev = False
        best_d = np.inf
        best_ok = False
        for g in range(nf):
            if used[g]:
                continue
            for side in range(2):
                e = r[fs[g]] if side == 0 else r[fe[g]]
                ok = not (an[cur] == e or ap[cur] == e or bn[cur] == e or bp[cur] == e)
                d = D[cur, e]
                if (ok and not best_ok) or (ok == best_ok and d < best_d):
                    best, best_rev, best_d, best_ok = g, side == 1, d, ok
        used[best] = True
        if best_rev:
            for i in range(fe[best], fs[best] - 1, -1):
                child[k] = r[i]
                k += 1
        else:
            for i in range(fs[best], fe[best] + 1):
                child[k] = r[i]
                k += 1
    return child


def segment_swap(tour: np.ndarray, rng: np.random.Generator, max_seg: int) -> np.ndarray:
    """Exchange two adjacent segments of random length in [1, max_seg] (a double-bridge kick
    localised to a random part of the tour)."""
    n = len(tour)
    if n < 4:
        return tour.copy()
    max_seg = max(1, min(max_seg, (n - 1) // 2))
    l1, l2 = rng.integers(1, max_seg + 1, size=2)
    start = int(rng.integers(n))
    t = np.roll(tour, -start)
    return np.concatenate([t[l1:l1 + l2], t[:l1], t[l1 + l2:]]).astype(np.int64)


class TSP(Problem):
    kind = "tsp"
    sense = "min"

    def __init__(self, name: str, path, reference: Reference = Reference(None), neighbours: int = 10,
                 max_kick_segment: int = 50):
        data = read_tsplib(path)
        self.name = name
        self.coords = data["coords"]
        self.edge_weight_type = data["edge_weight_type"]
        self.D = tsplib_distance(self.coords, self.edge_weight_type, rounding="tsplib")
        self.size = len(self.coords)
        self.reference = reference
        self.neigh = _neighbour_lists(self.D, neighbours)
        self.max_kick_segment = max_kick_segment

    def random_solution(self, rng):
        return rng.permutation(self.size).astype(np.int64)

    def key(self, sol):
        return float(tour_length(sol, self.D))

    def objective(self, sol):
        return self.key(sol), True

    def local_search(self, sol) -> Tuple[np.ndarray, float]:
        t = two_opt_or_opt(np.asarray(sol, dtype=np.int64), self.D, self.neigh)
        return t, self.key(t)

    def perturb(self, sol, strength, rng):
        t = sol
        for _ in range(max(1, int(strength))):
            t = segment_swap(t, rng, self.max_kick_segment)
        return t

    def crossover(self, a, b, rng):
        return dpx(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64), self.D,
                   int(rng.integers(self.size)))

    def validate(self, sol):
        check_permutation(sol, self.size)
