"""The five problem types of Chapter 6, all evaluated from a permutation.

Every encoding in :mod:`dvoa.encodings` produces a permutation of the problem's ``n`` items.
How a permutation becomes a solution is problem-specific and documented on each class
(Chapter 6 does not specify it; see docs/SPECIFICATION.md Sec. 3). ``evaluate`` is vectorised
over a batch of permutations, shape ``(m, n)``.

``evaluate`` returns ``(value, penalty)``: ``value`` is the objective in the problem's own sense
(``sense = "min"`` or ``"max"``), ``penalty >= 0`` is the amount of constraint violation
(0 = feasible). Only GAP can produce infeasible solutions.
"""
from __future__ import annotations

import zlib
from typing import Optional, Tuple

import numpy as np

from ..instances import (INSTANCES, InstanceInfo, instance_path, read_orlib_gap, read_qaplib, read_top,
                        read_tsplib, tsplib_distance)

DISTANCES = ("real", "tsplib")


class PermutationProblem:
    kind = ""
    sense = "min"

    def __init__(self, info: InstanceInfo):
        self.info = info
        self.name = info.key
        self.best_known: Optional[float] = info.best_known
        self.n = 0
        self.positions: Optional[np.ndarray] = None  # 2-D location of each item (Newton method)

    def evaluate(self, perms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    @property
    def exact_reference(self) -> bool:
        """True when ``best_known`` is a proven optimum of exactly this objective, so no
        feasible solution may beat it (checked by the evaluator)."""
        return self.info.proven_optimal

    def item_positions(self) -> np.ndarray:
        """Points used by the Newton method. Problems without coordinates (QAP, GAP) get fixed
        pseudo-random points in [0, 1]^2 derived from the instance name."""
        if self.positions is not None:
            return self.positions
        rng = np.random.default_rng(zlib.crc32(self.name.encode()))
        return rng.random((self.n, 2))


class TSP(PermutationProblem):
    """Tour = the permutation, closed back to its first city. Value = tour length."""
    kind, sense = "tsp", "min"

    def __init__(self, info: InstanceInfo, distance: str = "real"):
        super().__init__(info)
        if distance not in DISTANCES:
            raise ValueError(f"distance must be one of {DISTANCES}")
        d = read_tsplib(instance_path(info))
        self.D = tsplib_distance(d["coords"], d["edge_weight_type"], rounding=distance == "tsplib")
        self.n = len(self.D)
        self.positions = d["coords"]
        self.distance = distance

    @property
    def exact_reference(self) -> bool:
        return self.info.proven_optimal and self.distance == "tsplib"

    def evaluate(self, perms):
        nxt = np.roll(perms, -1, axis=1)
        return self.D[perms, nxt].sum(axis=1), np.zeros(len(perms))


class QAP(PermutationProblem):
    """Facility i is placed at location p[i]. Value = sum_ij A[i,j] * B[p[i], p[j]] (QAPLIB)."""
    kind, sense = "qap", "min"

    def __init__(self, info: InstanceInfo):
        super().__init__(info)
        self.A, self.B = read_qaplib(instance_path(info))
        self.n = len(self.A)

    def evaluate(self, perms):
        out = np.empty(len(perms))
        for s in range(0, len(perms), 512):  # chunks keep the (m, n, n) temporary small
            p = perms[s: s + 512]
            out[s: s + 512] = (self.A[None] * self.B[p[:, :, None], p[:, None, :]]).sum(axis=(1, 2))
        return out, np.zeros(len(perms))


class CVRP(PermutationProblem):
    """Giant-tour representation: the permutation orders the customers; a new route is
    opened whenever the next customer would exceed the vehicle capacity (greedy split, no
    fleet-size limit). Value = total distance of all routes."""
    kind, sense = "cvrp", "min"

    def __init__(self, info: InstanceInfo, distance: str = "real"):
        super().__init__(info)
        if distance not in DISTANCES:
            raise ValueError(f"distance must be one of {DISTANCES}")
        d = read_tsplib(instance_path(info))
        D = tsplib_distance(d["coords"], d["edge_weight_type"], rounding=distance == "tsplib")
        self.depot = d["depot"]
        self.customers = np.array([i for i in range(len(D)) if i != self.depot])
        self.D, self.demand, self.capacity = D, d["demand"], d["capacity"]
        if self.demand[self.customers].max() > self.capacity:
            raise ValueError("a customer demand exceeds the vehicle capacity")
        self.n = len(self.customers)
        self.positions = d["coords"][self.customers]
        self.distance = distance

    @property
    def exact_reference(self) -> bool:
        # The greedy split cannot represent every solution, but any solution it builds is a
        # valid CVRP solution, so it can never beat the proven optimum.
        return self.info.proven_optimal and self.distance == "tsplib"

    def routes(self, perm: np.ndarray):
        """The routes (lists of node indices, depot excluded) encoded by one permutation."""
        out, load, cur = [], 0, []
        for c in self.customers[perm]:
            if load + self.demand[c] > self.capacity:
                out.append(cur)
                cur, load = [], 0
            cur.append(int(c))
            load += self.demand[c]
        out.append(cur)
        return out

    def evaluate(self, perms):
        m = len(perms)
        nodes = self.customers[perms]
        load = np.zeros(m)
        cost = np.zeros(m)
        last = np.full(m, self.depot)
        for k in range(self.n):
            c = nodes[:, k]
            dem = self.demand[c]
            new_route = load + dem > self.capacity
            cost += np.where(new_route, self.D[last, self.depot] + self.D[self.depot, c], self.D[last, c])
            load = np.where(new_route, dem, load + dem)
            last = c
        cost += self.D[last, self.depot]
        return cost, np.zeros(m)


GAP_RULES = ("ratio", "profit")


class GAP(PermutationProblem):
    """OR-Library gap1-gap12 are maximisation problems. The permutation orders the jobs; each
    job goes, among the agents with enough remaining capacity, to the one with the highest
    profit per unit of resource (``rule="ratio"``, default) or the highest profit
    (``rule="profit"``). If no agent can take it, it goes to the agent with the most remaining
    capacity and the overload is returned as ``penalty`` (the solution is infeasible).

    The default is "ratio" because "profit" yields a feasible assignment for fewer than 0.5 % of
    random job orders on these instances (0 % on c848-1), against 97-100 % for "ratio"."""
    kind, sense = "gap", "max"

    def __init__(self, info: InstanceInfo, rule: str = "ratio"):
        super().__init__(info)
        if rule not in GAP_RULES:
            raise ValueError(f"rule must be one of {GAP_RULES}")
        d = read_orlib_gap(instance_path(info), info.index)
        self.profit, self.resource, self.capacity = d["profit"], d["resource"], d["capacity"]
        self.n = self.profit.shape[1]
        self.rule = rule
        self._score = self.profit / self.resource if rule == "ratio" else self.profit
        if np.any(self.resource != np.round(self.resource)) or self.resource.min() < 1:
            raise ValueError("GAP resources must be positive integers (penalty >= 1 per violation)")
        self.penalty_weight = 2.0 * float(self.profit.max(axis=0).sum()) + 1.0

    def evaluate(self, perms):
        m = len(perms)
        rem = np.repeat(self.capacity[None], m, axis=0)
        value = np.zeros(m)
        rows = np.arange(m)
        for k in range(self.n):
            j = perms[:, k]
            need = self.resource[:, j].T  # (m, agents)
            gain = self.profit[:, j].T
            score = self._score[:, j].T
            fits = need <= rem
            any_fit = fits.any(axis=1)
            best_fit = np.argmax(np.where(fits, score, -np.inf), axis=1)
            fallback = np.argmax(rem, axis=1)
            agent = np.where(any_fit, best_fit, fallback)
            rem[rows, agent] -= need[rows, agent]
            value += gain[rows, agent]
        penalty = np.clip(-rem, 0, None).sum(axis=1)
        return value, penalty

    def assignment(self, perm: np.ndarray) -> np.ndarray:
        """Agent of each job (index = job) for one permutation (same rule as ``evaluate``)."""
        rem = self.capacity.copy()
        agent_of = np.empty(self.n, dtype=int)
        for j in perm:
            need, score = self.resource[:, j], self._score[:, j]
            fits = need <= rem
            a = int(np.argmax(np.where(fits, score, -np.inf))) if fits.any() else int(np.argmax(rem))
            rem[a] -= need[a]
            agent_of[j] = a
        return agent_of


class TOP(PermutationProblem):
    """Team orienteering (maximisation). The permutation orders the customers; each customer is
    appended to the first path that can still reach the end point within ``tmax``, otherwise it
    is skipped. Value = total score collected. Always feasible."""
    kind, sense = "top", "max"

    def __init__(self, info: InstanceInfo):
        super().__init__(info)
        d = read_top(instance_path(info))
        xy = d["coords"]
        self.D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        self.start, self.end = 0, len(xy) - 1
        self.customers = np.arange(1, len(xy) - 1)
        self.score, self.paths, self.tmax = d["score"], d["paths"], d["tmax"]
        self.n = len(self.customers)
        self.positions = xy[self.customers]

    def evaluate(self, perms):
        m, P = len(perms), self.paths
        nodes = self.customers[perms]
        last = np.full((m, P), self.start)
        used = np.zeros((m, P))  # travelled length from start to the last node of each path
        value = np.zeros(m)
        rows = np.arange(m)
        eps = 1e-9
        for k in range(self.n):
            c = nodes[:, k]
            total = used + self.D[last, c[:, None]] + self.D[c, self.end][:, None]
            ok = total <= self.tmax + eps
            take = ok.any(axis=1)
            p = np.argmax(ok, axis=1)  # first path that fits
            r = rows[take]
            used[r, p[take]] += self.D[last[r, p[take]], c[take]]
            last[r, p[take]] = c[take]
            value[take] += self.score[c[take]]
        return value, np.zeros(m)


PROBLEM_TYPES = {"tsp": TSP, "qap": QAP, "cvrp": CVRP, "gap": GAP, "top": TOP}


def make_problem(key: str, distance: str = "real", gap_rule: str = "ratio") -> PermutationProblem:
    info = INSTANCES[key]
    cls = PROBLEM_TYPES[info.kind]
    if info.kind in ("tsp", "cvrp"):
        return cls(info, distance=distance)
    if info.kind == "gap":
        return cls(info, rule=gap_rule)
    return cls(info)
