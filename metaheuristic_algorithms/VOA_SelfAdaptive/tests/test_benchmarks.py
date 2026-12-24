import numpy as np
import pytest

from savoa.benchmarks import BENCHMARKS, get_benchmark, random_shift, shifted
from savoa.reference import FUNCTION_ORDER

ALL = list(BENCHMARKS)


def test_registry_matches_dissertation_function_list():
    assert set(ALL) == set(FUNCTION_ORDER) and len(ALL) == 16


@pytest.mark.parametrize("key", ALL)
@pytest.mark.parametrize("n", [2, 3, 30, 100])
def test_value_at_known_optimum(key, n):
    b = get_benchmark(key)
    x = b.optimum_x(n)
    assert np.all((b.lower <= x) & (x <= b.upper)), "optimum must lie inside the domain"
    assert b(x) == pytest.approx(b.optimum_f(n), abs=1e-9 * max(1.0, abs(b.optimum_f(n))))


@pytest.mark.parametrize("key", ALL)
def test_no_random_point_beats_the_optimum(key):
    b, n = get_benchmark(key), 10
    X = np.random.default_rng(0).uniform(b.lower, b.upper, (5000, n))
    assert np.all(b(X) >= b.optimum_f(n) - 1e-9 * max(1.0, abs(b.optimum_f(n))))


@pytest.mark.parametrize("key", ALL)
def test_vectorised_equals_row_by_row(key):
    b = get_benchmark(key)
    X = np.random.default_rng(1).uniform(b.lower, b.upper, (7, 6))
    np.testing.assert_allclose(b(X), [b(x) for x in X], rtol=1e-12, atol=1e-12)
    assert b(X).shape == (7,) and np.ndim(b(X[0])) == 0


def test_hand_computed_values():
    assert get_benchmark("sphere")(np.array([1.0, 2.0])) == 5.0
    assert get_benchmark("rosenbrock")(np.array([0.0, 0.0])) == 1.0  # 100*(0)^2 + (0-1)^2
    assert get_benchmark("rosenbrock")(np.array([2.0, 0.0])) == pytest.approx(100 * 16 + 1)
    assert get_benchmark("schwefel_2_21")(np.array([-3.0, 2.0])) == 3.0
    assert get_benchmark("schwefel_1_2")(np.array([1.0, 2.0])) == 1.0 + 9.0
    assert get_benchmark("schwefel_2_22")(np.array([-2.0, 3.0])) == 5.0 + 6.0
    assert get_benchmark("rastrigin")(np.array([1.0, 0.0])) == pytest.approx(1.0)
    # standard Ackley: 20 + e - 20 exp(-0.2 sqrt(mean x^2)) - exp(mean cos(2 pi x))
    x = np.array([1.0, 1.0])
    expected = -20 * np.exp(-0.2) - np.exp(1.0) + 20 + np.e
    assert get_benchmark("ackley")(x) == pytest.approx(expected)


def test_griewank_is_finite_at_first_coordinate():
    # Regression: the C++ code divided by sqrt(0) for the first coordinate and returned NaN.
    g = get_benchmark("griewank")
    x = np.array([3.0, -1.0, 2.0])
    i = np.arange(1, 4)
    expected = np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(i))) + 1
    assert np.isfinite(g(x)) and g(x) == pytest.approx(expected)


def test_easom_optimum_is_minus_one_in_odd_and_even_dimensions():
    e = get_benchmark("easom")
    for n in (2, 3, 7, 30):
        assert e(np.full(n, np.pi)) == pytest.approx(-1.0)


@pytest.mark.parametrize("key", [k for k in ALL if BENCHMARKS[k].shift_safe])
def test_location_shift_moves_the_optimum(key):
    b, n = get_benchmark(key), 12
    o = random_shift(b, n, np.random.default_rng(5))
    x_star = b.optimum_x(n) + o
    assert np.all((b.lower <= x_star) & (x_star <= b.upper))
    f = shifted(b, o)
    assert f(x_star[None, :])[0] == pytest.approx(b.optimum_f(n), abs=1e-9 * max(1.0, abs(b.optimum_f(n))))


def test_schwefel_2_26_cannot_be_shifted():
    # Outside [-500, 500] Schwefel 2.26 goes below -418.98 n, so f(x - o) would break f*.
    b = get_benchmark("schwefel_2_26")
    assert not b.shift_safe
    with pytest.raises(ValueError):
        random_shift(b, 5, np.random.default_rng(0))
