import numpy as np
import pytest

from dvoa.instances import DATA, INSTANCES, read_qaplib_solution, tsplib_distance
from dvoa.chapter6.problems import CVRP, GAP, QAP, TOP, TSP, make_problem
from dvoa.chapter6.reference import CANDIDATES


def perms(n, m, seed=0):
    rng = np.random.default_rng(seed)
    return np.argsort(rng.random((m, n)), axis=1)


def test_every_candidate_instance_loads():
    for prob, cands in CANDIDATES.items():
        for key, _, _ in cands:
            if key is not None:
                p = make_problem(key)
                assert p.kind == prob and p.n > 0


@pytest.mark.parametrize("key", ["had12", "had16", "had20", "kra30a", "kra30b", "kra32"])
def test_qaplib_optimal_permutation_reaches_best_known(key):
    p = make_problem(key)
    _, perm = read_qaplib_solution(DATA / "qap" / f"{key}.sln")
    vals = [p.evaluate(x[None])[0][0] for x in (perm, np.argsort(perm))]
    assert min(vals) == p.best_known


def test_kra32_solution_file_value_is_corrected():
    # kra32.sln prints 88900 but its permutation costs 88700 (QAPLIB's listed optimum).
    assert read_qaplib_solution(DATA / "qap" / "kra32.sln")[0] == 88900
    assert INSTANCES["kra32"].best_known == 88700


def test_qap_vectorised_matches_naive():
    p = make_problem("had12")
    P = perms(p.n, 20)
    naive = [sum(p.A[i, j] * p.B[x[i], x[j]] for i in range(p.n) for j in range(p.n)) for x in P]
    assert np.allclose(p.evaluate(P)[0], naive)


def test_tsplib_distances():
    c = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
    assert tsplib_distance(c, "EUC_2D", False)[0, 1] == 5.0
    assert tsplib_distance(c, "EUC_2D", True)[0, 2] == 1.0  # nint(1.414)
    att = tsplib_distance(c, "ATT", True)[0, 1]  # r = sqrt(25/10) = 1.58 -> t = 2 >= r -> 2
    assert att == 2.0
    assert tsplib_distance(np.array([[0.0, 0.0], [0.0, 3.0]]), "ATT", True)[0, 1] == 1.0  # r=0.949, t=1


def test_tsp_tour_length_and_rotation_invariance():
    p = make_problem("berlin52")
    P = perms(p.n, 10)
    naive = [sum(p.D[x[i], x[(i + 1) % p.n]] for i in range(p.n)) for x in P]
    v = p.evaluate(P)[0]
    assert np.allclose(v, naive)
    # A rotated permutation is the same closed tour: the literal "1-opt" cannot change a TSP value.
    assert np.allclose(p.evaluate(np.roll(P, 7, axis=1))[0], v)


def test_tsp_rounding_mode_only_changes_distances():
    a, b = make_problem("eil76", "real"), make_problem("eil76", "tsplib")
    assert np.all(b.D == np.floor(a.D + 0.5))
    assert b.exact_reference and not a.exact_reference


def test_cvrp_routes_respect_capacity_and_cost():
    p = make_problem("A-n32-k5")
    for x in perms(p.n, 10):
        routes = p.routes(x)
        assert sorted(c for r in routes for c in r) == sorted(p.customers.tolist())
        assert all(p.demand[r].sum() <= p.capacity for r in routes)
        cost = sum(p.D[p.depot, r[0]] + sum(p.D[r[i], r[i + 1]] for i in range(len(r) - 1)) + p.D[r[-1], p.depot]
                   for r in routes)
        assert np.isclose(p.evaluate(x[None])[0][0], cost)


def test_gap_feasible_solutions_respect_capacity_and_value():
    p = make_problem("c515-1")
    P = perms(p.n, 200, seed=3)
    value, penalty = p.evaluate(P)
    for x, v, pen in zip(P, value, penalty):
        a = p.assignment(x)
        load = np.zeros(len(p.capacity))
        np.add.at(load, a, p.resource[a, np.arange(p.n)])
        assert np.isclose(v, p.profit[a, np.arange(p.n)].sum())
        assert np.isclose(pen, np.clip(load - p.capacity, 0, None).sum())
    assert (penalty == 0).any() and np.all(value[penalty == 0] <= 336)


def test_top_paths_within_budget():
    p = make_problem("p1.2.g")
    P = perms(p.n, 50)
    v, pen = p.evaluate(P)
    assert np.all(pen == 0) and np.all(v >= 0) and np.all(v <= p.score.sum())
    # Re-build paths for one permutation with the same first-fit rule and check the time budget.
    x = P[0]
    paths = [[p.start] for _ in range(p.paths)]
    used = [0.0] * p.paths
    total = 0.0
    for c in p.customers[x]:
        for k in range(p.paths):
            last = paths[k][-1]
            if used[k] + p.D[last, c] + p.D[c, p.end] <= p.tmax + 1e-9:
                used[k] += p.D[last, c]
                paths[k].append(c)
                total += p.score[c]
                break
    assert np.isclose(total, v[0])
    assert all(u + p.D[pp[-1], p.end] <= p.tmax + 1e-9 for u, pp in zip(used, paths))


def test_item_positions_for_problems_without_coordinates_are_fixed():
    a, b = make_problem("had12").item_positions(), make_problem("had12").item_positions()
    assert np.array_equal(a, b) and a.shape == (12, 2)


def test_bad_distance_mode():
    with pytest.raises(ValueError):
        make_problem("att48", distance="manhattan")
