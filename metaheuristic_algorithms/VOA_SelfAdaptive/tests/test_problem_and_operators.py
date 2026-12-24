import numpy as np
import pytest

from savoa import Benchmark, BudgetExhausted, Problem, get_benchmark
from savoa.operators import antivirus, repair_out_of_bounds


def make(max_fes=100, n=5, key="sphere"):
    return Problem(get_benchmark(key), n, max_fes)


def test_budget_is_counted_and_enforced():
    p = make(max_fes=10)
    p.evaluate(np.zeros((4, 5)))
    assert p.fes == 4 and p.remaining == 6
    with pytest.raises(BudgetExhausted):
        p.evaluate(np.zeros((7, 5)))
    p.evaluate(np.zeros((6, 5)))
    assert p.remaining == 0


def test_best_is_tracked_independently_of_the_caller():
    p = make()
    p.evaluate(np.full((1, 5), 3.0))
    p.evaluate(np.full((1, 5), 1.0))
    p.evaluate(np.full((1, 5), 2.0))
    assert p.best_f == 5.0 and np.all(p.best_x == 1.0) and p.best_error == 5.0


def test_rejects_points_outside_the_domain_and_bad_shapes():
    p = make()
    with pytest.raises(ValueError):
        p.evaluate(np.full((1, 5), 101.0))
    with pytest.raises(ValueError):
        p.evaluate(np.zeros((1, 4)))


def test_trace_is_monotone_and_ends_at_budget():
    p = make(max_fes=1000)
    rng = np.random.default_rng(0)
    while p.remaining:
        p.evaluate(rng.uniform(-100, 100, (min(37, p.remaining), 5)))
    fes, err = zip(*p.trace)
    assert fes[-1] == 1000 and list(fes) == sorted(fes)
    assert all(a >= b for a, b in zip(err, err[1:]))


def test_repair_regenerates_only_infeasible_coordinates():
    rng = np.random.default_rng(0)
    lo, hi = np.full(3, -1.0), np.full(3, 1.0)
    X = np.array([[0.5, 2.0, -0.2], [-5.0, 0.1, 0.3]])
    Y = repair_out_of_bounds(X.copy(), lo, hi, rng)
    assert np.all((Y >= lo) & (Y <= hi))
    assert Y[0, 0] == 0.5 and Y[0, 2] == -0.2 and Y[1, 1] == 0.1 and Y[1, 2] == 0.3


@pytest.mark.parametrize("seed", range(50))
def test_antivirus_protects_strong_and_respects_eq_3_1(seed):
    rng = np.random.default_rng(seed)
    m, s = int(rng.integers(2, 40)), int(rng.integers(1, 6))
    F = np.sort(rng.normal(size=m))
    keep, killed = antivirus(F, s, rng)
    assert keep[: min(s, m)].all()
    assert 0 <= killed <= m - min(s, m) and killed == int((~keep).sum())


def test_antivirus_kills_worse_than_average_first():
    F = np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0])  # mean 34.5 -> only the last two are worse

    class FixedAmount:  # rng stub: amount = 2
        def integers(self, lo, hi, endpoint):
            return 2

    keep, killed = antivirus(F, 1, FixedAmount())
    assert killed == 2 and list(keep) == [True, True, True, True, False, False]


def test_value_below_the_known_optimum_is_an_error():
    from savoa.benchmarks import Benchmark
    fake = Benchmark("fake", "fake", lambda X: np.sum(X, axis=-1), -1, 1, 0.0)  # claims f* = 0, wrong
    p = Problem(fake, 2, 10)
    with pytest.raises(AssertionError):
        p.evaluate(np.full((1, 2), -1.0))


def test_shifting_an_unsafe_benchmark_is_refused():
    with pytest.raises(ValueError):
        Problem(get_benchmark("schwefel_2_26"), 3, 10, shift=np.ones(3))


def test_overflow_to_inf_is_a_valid_worst_value_but_nan_is_an_error():
    """Schwefel 2.22 at 1000D: prod |x_i| overflows float64 at random points. The run must go on
    (inf ranks worst) and reach finite values; NaN stays an error."""
    from savoa import VOA

    p = Problem(get_benchmark("schwefel_2_22"), 1000, 30_000)
    r = VOA().run(p, np.random.default_rng(0))
    assert r.fes == 30_000 and np.isfinite(r.best_error)
    bad = Benchmark("nan", "nan", lambda x: np.full(x.shape[0], np.nan), -1, 1, 0.0)
    with pytest.raises(FloatingPointError):
        Problem(bad, 2, 10).evaluate(np.zeros((1, 2)))
