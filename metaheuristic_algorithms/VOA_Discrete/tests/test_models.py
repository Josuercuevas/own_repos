"""Problem models: objective values, local search, moves (checked against independent code)."""
import itertools

import numpy as np
import pytest

from dvoa.instances import DATA, read_orlib_gap, read_single_gap
from dvoa.problems import GAP, QAP, load
from dvoa.problems.cvrp import split
from dvoa.problems.qap import best_improvement, qap_cost, swap_delta

SAMPLES = [("tsp", "berlin52"), ("tsp", "a280"), ("tsp", "att48"), ("cvrp", "A-n32-k5"),
           ("cvrp", "X-n101-k25"), ("cvrp", "X-n237-k14"), ("qap", "had12"), ("qap", "kra30a"), ("gap", "c515-1"),
           ("gap", "d05100"), ("top", "p1.2.p"), ("top", "p1.4.p"), ("pfsp", "ta001"), ("pfsp", "ta055"),
           ("mkp", "mk5.100-00"), ("mkp", "mk30.250-04")]


def independent_objective(p, sol):
    """Objective recomputed from scratch with plain numpy/python (no numba kernels)."""
    if p.kind == "tsp":
        return float(p.D[sol, np.roll(sol, -1)].sum()), True
    if p.kind == "qap":
        return float((p.A * p.B[np.ix_(sol, sol)]).sum()), True
    if p.kind == "cvrp":
        cost = 0.0
        for r in p.routes(sol):
            nodes = [0] + r + [0]
            assert p.q[r].sum() <= p.Q
            cost += sum(p.D[a, b] for a, b in zip(nodes, nodes[1:]))
        return cost, True
    if p.kind == "gap":
        val = sum(p.C[sol[j], j] for j in range(p.size))
        loads = np.zeros(p.m)
        for j in range(p.size):
            loads[sol[j]] += p.R[sol[j], j]
        return float(val), bool(np.all(loads <= p.cap))
    if p.kind == "top":
        paths = p.paths(sol)
        ok = all(sum(p.D[a, b] for a, b in zip([0] + q + [p.nc + 1], q + [p.nc + 1])) <= p.tmax + 1e-9
                 for q in paths)
        return float(sum(p.score[c] for q in paths for c in q)), ok
    if p.kind == "pfsp":
        C = np.zeros(p.m)
        for j in sol:
            for i in range(p.m):
                C[i] = max(C[i], C[i - 1] if i else 0.0) + p.P[i, j]
        return float(C[-1]), True
    if p.kind == "mkp":
        x = np.asarray(sol, dtype=bool)
        return float(p.p[x].sum()), bool(np.all(p.W[:, x].sum(axis=1) <= p.b))
    raise AssertionError


@pytest.mark.parametrize("kind,key", SAMPLES)
def test_local_search_valid_and_never_worse(kind, key):
    p = load(kind, key)
    rng = np.random.default_rng(7)
    for _ in range(8):
        s = p.random_solution(rng)
        p.validate(s)
        s2, k2 = p.local_search(s)
        p.validate(s2)
        assert k2 == pytest.approx(p.key(s2))
        assert k2 <= p.key(s) + 1e-9
        value, feasible = p.objective(s2)
        assert (value, feasible) == pytest.approx(independent_objective(p, s2))
        if feasible:
            assert p.key(s2) == pytest.approx(p.sign * value)
        # moves keep solutions well-formed
        for k in (1, 3, 10):
            p.validate(p.perturb(s2, k, rng))
        p.validate(p.crossover(s2, p.random_solution(rng), rng))


@pytest.mark.parametrize("kind,key", SAMPLES)
def test_local_search_is_deterministic(kind, key):
    p = load(kind, key)
    s = p.random_solution(np.random.default_rng(3))
    a, ka = p.local_search(s)
    b, kb = p.local_search(s)
    assert np.array_equal(a, b) and ka == kb


def test_tsp_two_opt_optimal_with_full_candidate_lists():
    """2-opt is exact w.r.t. the candidate lists (the gain criterion loses no move); Or-opt uses
    the usual neighbour-list pruning, which is a heuristic, so only 2-opt is checked here."""
    from dvoa.problems.tsp import TSP
    p = TSP("berlin52", DATA / "tsp" / "berlin52.tsp", neighbours=51)
    rng = np.random.default_rng(0)
    for _ in range(5):
        t, _ = p.local_search(p.random_solution(rng))
        n = p.size
        for i, j in itertools.combinations(range(n), 2):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            a, b, c, d = t[i], t[i + 1], t[j], t[(j + 1) % n]
            assert p.D[a, c] + p.D[b, d] - p.D[a, b] - p.D[c, d] >= -1e-9


def test_tsplib_distance_conventions():
    # TSPLIB optimal tours are integer lengths; att48 uses the pseudo-Euclidean ATT distance
    p = load("tsp", "att48")
    assert p.edge_weight_type == "ATT"
    assert np.all(p.D == np.round(p.D))


def test_qap_delta_and_local_optimum_asymmetric():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(4, 12))
        A = rng.integers(0, 10, (n, n)).astype(float)
        B = rng.integers(0, 10, (n, n)).astype(float)
        p = rng.permutation(n)
        for r, s in itertools.permutations(range(n), 2):
            q = p.copy()
            q[r], q[s] = q[s], q[r]
            assert qap_cost(q, A, B) - qap_cost(p, A, B) == pytest.approx(swap_delta(p, A, B, r, s))
        p2 = best_improvement(p, A, B)
        assert qap_cost(p2, A, B) <= qap_cost(p, A, B)
        for r, s in itertools.combinations(range(n), 2):
            assert swap_delta(p2, A, B, r, s) >= -1e-9


def test_gap_key_lexicographic_and_local_optimum():
    rng = np.random.default_rng(0)
    m, n = 3, 7
    C = rng.integers(5, 30, (m, n)).astype(float)
    R = rng.integers(1, 10, (m, n)).astype(float)
    cap = R.sum(1) / 2.2
    for sense in ("min", "max"):
        g = GAP("t", C, R, cap, sense)
        everything = [np.array(x) for x in itertools.product(range(m), repeat=n)]
        feas = [g.key(x) for x in everything if g.objective(x)[1]]
        infeas = [g.key(x) for x in everything if not g.objective(x)[1]]
        assert max(feas) < min(infeas)
        for _ in range(20):
            s, k = g.local_search(rng.integers(0, m, n))
            for j, i in itertools.product(range(n), range(m)):
                t = s.copy()
                t[j] = i
                assert g.key(t) >= k - 1e-9
            for j, l in itertools.combinations(range(n), 2):
                t = s.copy()
                t[j], t[l] = t[l], t[j]
                assert g.key(t) >= k - 1e-9


def test_gap_files_agree():
    """Yagiura's single-problem files equal the corresponding OR-Library problems."""
    a = read_single_gap(DATA / "gap" / "d05100")
    b = read_orlib_gap(DATA / "gap" / "gapd.txt", 1)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert load("gap", "d05100").sense == "min" and load("gap", "c515-1").sense == "max"


def test_cvrp_split_is_optimal():
    p = load("cvrp", "A-n32-k5")
    rng = np.random.default_rng(0)
    for _ in range(100):
        g = rng.permutation(np.arange(1, p.size + 1))[:8]
        best = np.inf
        for mask in range(1 << 7):
            cuts = [0] + [i + 1 for i in range(7) if mask >> i & 1] + [8]
            cost, ok = 0.0, True
            for a, b in zip(cuts, cuts[1:]):
                r = g[a:b]
                if p.q[r].sum() > p.Q:
                    ok = False
                    break
                nodes = [0, *r, 0]
                cost += sum(p.D[x, y] for x, y in zip(nodes, nodes[1:]))
            if ok:
                best = min(best, cost)
        assert split(g, p.D, p.q, p.Q)[0] == pytest.approx(best)


def test_cvrp_x_reference_solutions_reach_their_values():
    """Every vendored CVRPLIB set-X solution is feasible for the model, and its cost recomputed
    with the model's distances equals both the cost printed in the file and the reference in
    bks.csv. The optimal split of the same customer order can only be cheaper or equal."""
    import re
    from dvoa.problems import reference
    files = sorted((DATA / "cvrp").glob("X-*.sol"))
    assert len(files) == 100
    for path in files:
        name = path.stem
        p = load("cvrp", name)
        text = path.read_text()
        routes = [[int(c) for c in line.split(":")[1].split()] for line in text.splitlines()
                  if line.startswith("Route")]
        assert sorted(c for r in routes for c in r) == list(range(1, p.size + 1)), name
        cost = 0.0
        for r in routes:
            assert p.q[r].sum() <= p.Q, name
            nodes = [0, *r, 0]
            cost += sum(p.D[a, b] for a, b in zip(nodes, nodes[1:]))
        printed = float(re.search(r"Cost\s+(\S+)", text).group(1))
        assert cost == printed == reference("cvrp", name).value, name
        assert p.key(np.array([c - 1 for r in routes for c in r])) <= cost


def test_cvrp_reference_conventions():
    from dvoa.problems import reference
    assert load("cvrp", "X-n101-k25").reference_comparable
    assert reference("cvrp", "X-n101-k25").status == "optimal"
    assert reference("cvrp", "P-n55-k15").status == "fixed_fleet"  # fixed-fleet optimum


def test_qap_reference_solutions_reach_their_values():
    """The objective reproduces QAPLIB's published optimum from its solution file."""
    from dvoa.instances import read_qaplib_solution
    for name in ("had12", "had20", "kra32"):
        q = QAP(name, DATA / "qap" / f"{name}.dat")
        _, perm = read_qaplib_solution(DATA / "qap" / f"{name}.sln")
        assert min(q.key(perm), q.key(np.argsort(perm))) == {"had12": 1652, "had20": 6922, "kra32": 88700}[name]


def test_top_infeasible_ranks_last():
    p = load("top", "p1.2.p")
    tokens = np.arange(p.nc + p.m)  # all customers on the first path: far over tmax
    assert not p.objective(tokens)[1]
    assert p.key(tokens) > 0 > p.key(p.local_search(tokens)[0])


# tai40a: the permutation in QAPLIB's tai40a.sln costs 3750110, not the value 3139370 printed in
# the same file (the published best known value). tai40a is a tuning instance only.
QAP_SLN_EXCEPTIONS = {"tai40a"}


def test_qap_reference_values_are_reached_by_the_published_permutations():
    """Every QAPLIB .sln permutation (in either of the two conventions used by QAPLIB) reaches the
    reference value of bks.csv, so the QAP gaps are measured against reachable values."""
    from dvoa.instances import read_qaplib_solution
    from dvoa.problems import available, reference
    checked = 0
    for name in available("qap"):
        path = DATA / "qap" / f"{name}.sln"
        ref = reference("qap", name).value
        if not path.exists() or ref is None or name in QAP_SLN_EXCEPTIONS:
            continue
        q = load("qap", name)
        _, perm = read_qaplib_solution(path)
        assert min(q.key(perm), q.key(np.argsort(perm))) <= ref, name
        checked += 1
    assert checked >= 100


def test_taillard_instances_and_best_known_schedules():
    """The generated Taillard instances reproduce the published first row of ta001, and every
    best known schedule of the vendored dataset reaches its makespan (= the reference value)."""
    import csv
    assert load("pfsp", "ta001").P[0, :10].tolist() == [54, 83, 15, 71, 77, 36, 53, 38, 27, 87]
    n = 0
    with open(DATA / "pfsp" / "Taillard_UB_Schedules_v9.csv") as fh:
        for row in csv.reader(fh, delimiter=";"):
            if row[0] == "Name":
                continue
            p = load("pfsp", row[0].lower())
            perm = np.array([int(x) - 1 for x in row[7].split()])
            assert p.key(perm) == float(row[4]) == p.reference.value
            n += 1
    assert n == 120


def test_pfsp_best_insertion_matches_brute_force():
    from dvoa.problems.pfsp import best_insertion, makespan
    p = load("pfsp", "ta012")
    rng = np.random.default_rng(4)
    seq = rng.permutation(p.size)
    job, rest = seq[0], seq[1:].copy()
    pos, c = best_insertion(rest, len(rest), job, p.P)
    brute = [makespan(np.insert(rest, k, job), p.P) for k in range(len(rest) + 1)]
    assert c == min(brute) and brute[pos] == c


def test_mkp_lp_bounds_match_an_independent_lp_solve():
    from scipy.optimize import linprog
    for key in ("mk5.100-00", "mk10.250-13"):
        p = load("mkp", key)
        r = linprog(-p.p, A_ub=p.W, b_ub=p.b, bounds=[(0, 1)] * p.size, method="highs")
        assert -r.fun == pytest.approx(p.reference.value, rel=1e-8)
        x = p.local_search(p.random_solution(np.random.default_rng(0)))[0]
        assert p.objective(x)[1] and p.objective(x)[0] <= p.reference.value
