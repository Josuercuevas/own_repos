import numpy as np
import pytest

from dvoa.chapter6.encodings import ENCODINGS, Newton, make_encoding
from dvoa.chapter6.operators import (antivirus, block_exchange, block_exchange_at, insert_at, insert_move,
                            repair_out_of_bounds, reverse_at, rotate_at, rotate_one_cut, swap_mutation,
                            two_opt_reversal, voa_replicate)
from dvoa.chapter6.problems import make_problem


def is_perm(P, n):
    return np.all(np.sort(P, axis=1) == np.arange(n))


def test_fig_6_3a_one_cut_example():
    # Fig. 6.3(a): cut before decision variable 5 -> 5,6,7,...,n,1,2,3,4
    x = np.arange(10)[None]
    assert rotate_at(x, np.array([4])).tolist() == [[4, 5, 6, 7, 8, 9, 0, 1, 2, 3]]


def test_fig_6_3b_two_cut_example():
    # Fig. 6.3(b): cuts before variables 4 and 7 -> 4,5,6,1,2,3,7,8,...
    x = np.arange(10)[None]
    assert block_exchange_at(x, np.array([3]), np.array([6])).tolist() == [[3, 4, 5, 0, 1, 2, 6, 7, 8, 9]]


def test_insert_and_reversal_examples():
    x = np.arange(6)[None]
    assert insert_at(x, np.array([1]), np.array([4])).tolist() == [[0, 4, 1, 2, 3, 5]]
    assert reverse_at(x, np.array([1]), np.array([4])).tolist() == [[0, 4, 3, 2, 1, 5]]


@pytest.mark.parametrize("move", [rotate_one_cut, block_exchange, insert_move, two_opt_reversal])
@pytest.mark.parametrize("n", [2, 3, 12, 51])
def test_moves_return_permutations_and_change_them(move, n):
    rng = np.random.default_rng(n)
    P = np.argsort(rng.random((500, n)), axis=1)
    C = move(P, rng)
    assert is_perm(C, n)
    assert np.all((C != P).any(axis=1))  # every move changes the sequence


def test_swap_mutation_rate():
    rng = np.random.default_rng(0)
    n, m = 40, 4000
    P = np.tile(np.arange(n), (m, 1))
    for T in (0.95, 0.75):
        C = swap_mutation(P, T, rng)
        assert is_perm(C, n)
        moved = (C != P).sum(axis=1).mean()
        # each swap moves at most 2 entries; expected swaps per child = (1 - T) * n
        assert 0.8 * (1 - T) * n <= moved <= 2.0 * (1 - T) * n + 0.5


def test_voa_replicate_and_repair():
    rng = np.random.default_rng(1)
    P = rng.uniform(0.1, 1.0, (300, 7))
    C = voa_replicate(P, np.float64(1.0), rng)
    assert np.all(np.abs(C - P) <= np.abs(P) + 1e-12)  # |child - parent| <= |parent|
    S = voa_replicate(P, np.float64(1.0 / 10), rng)
    assert np.all(np.abs(S - P) <= np.abs(P) / 10 + 1e-12)
    repair_out_of_bounds(C, np.zeros(7), np.ones(7), rng)
    assert np.all((C >= 0) & (C <= 1))


def test_antivirus_never_kills_strong_and_kills_worst_first():
    rng = np.random.default_rng(2)
    for _ in range(200):
        F = np.sort(rng.random(30))
        keep, killed = antivirus(F, 5, rng)
        assert keep[:5].all() and (~keep).sum() == killed <= 25


@pytest.mark.parametrize("enc", sorted(ENCODINGS))
@pytest.mark.parametrize("inst", ["had12", "A-n32-k5", "c515-1", "p1.2.c", "berlin52"])
def test_every_encoding_produces_permutations(enc, inst):
    p = make_problem(inst)
    e = make_encoding(enc, p)
    rng = np.random.default_rng(0)
    G = e.init(40, rng)
    assert is_perm(e.decode(G, rng), p.n)
    for child in (e.strong(G, 3, rng), e.common(G, 3, rng)):
        assert child.shape == G.shape
        assert is_perm(e.decode(child, rng), p.n)


def test_newton_with_constant_masses_is_the_distance_order():
    p = make_problem("eil76")
    e = Newton(p)
    rng = np.random.default_rng(4)
    G = e.init(50, rng)
    d = ((p.positions[None] - G[:, None]) ** 2).sum(-1)
    assert np.array_equal(e.decode(G, rng), np.argsort(d, axis=1, kind="stable"))


def test_unknown_encoding():
    with pytest.raises(ValueError):
        make_encoding("nope", make_problem("had12"))


def test_two_cut_points_are_uniform():
    from collections import Counter
    rng = np.random.default_rng(9)
    n, m = 6, 60000
    P = np.tile(np.arange(n), (m, 1))
    C = block_exchange(P, rng)
    # the first element of the child is x[a]; with uniform 1 <= a < b <= 5 each pair has prob 1/10,
    # so a = 1..4 occurs with probabilities 4/10, 3/10, 2/10, 1/10
    freq = Counter(C[:, 0].tolist())
    for a, p in zip(range(1, 5), (0.4, 0.3, 0.2, 0.1)):
        assert abs(freq[a] / m - p) < 0.01
