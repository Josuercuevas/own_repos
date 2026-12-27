"""VOA (the original algorithm, NumPy): regression, budget, operators."""
import json
import platform
from pathlib import Path

import numpy as np
import pytest

from voa import VOA, Benchmark, Problem, VOAConfig, get_benchmark
from voa.cpu import BudgetExhausted, antivirus, repair_out_of_bounds

FROZEN = json.loads((Path(__file__).parent / "data" / "voa_regression.json").read_text())
# The frozen runs were recorded on an Apple Silicon Mac. NumPy's vectorised math (sums, exp, sin,
# ...) differs in the last bit between CPU families (e.g. AVX-512 on x86), and a run of thousands of
# iterations amplifies that, so bit-for-bit equality is only defined on the recording platform.
SAME_PLATFORM_AS_FROZEN = platform.system() == "Darwin" and platform.machine() == "arm64"


def run(key="sphere", n=10, fes=20_000, seed=0, config=VOAConfig()):
    return VOA(config).run(Problem(get_benchmark(key), n, fes), np.random.default_rng(seed))


@pytest.mark.skipif(not SAME_PLATFORM_AS_FROZEN,
                    reason="frozen runs were recorded on Apple Silicon; floats differ in the last bit elsewhere")
@pytest.mark.parametrize("case", FROZEN, ids=[f"{c['function']}-{c['dim']}D" for c in FROZEN])
def test_reproduces_the_frozen_runs_bit_for_bit(case):
    """33 complete runs recorded before the code was restructured (16 functions at 10D and 30D,
    plus Schwefel 2.22 at 1000D, which overflows to +inf at the start)."""
    r = run(case["function"], case["dim"], case["max_fes"], case["seed"], VOAConfig(**case["config"]))
    assert r.best_f == case["best_f"] and r.iterations == case["iterations"]
    assert [list(t) for t in r.trace] == case["trace"]


@pytest.mark.parametrize("fes", [1, 2, 3, 57, 5_000])
def test_uses_exactly_the_budget(fes):
    assert run(fes=fes).fes == fes


def test_same_seed_same_run_different_seed_different_run():
    a, b, c = run(seed=1), run(seed=1), run(seed=2)
    assert a.best_f == b.best_f and a.trace == b.trace and a.best_f != c.best_f


def test_result_fields():
    r = run(key="rastrigin")
    assert r.best_error == pytest.approx(abs(r.best_f))
    assert float(get_benchmark("rastrigin")(r.best_x)) == r.best_f
    assert r.config == VOAConfig().__dict__ and 1 <= r.final_population <= 1000
    ints = [i for _, _, i in r.history]
    assert ints == sorted(ints)


def test_problem_rejects_overspending_and_points_outside_the_domain():
    p = Problem(get_benchmark("sphere"), 3, 2)
    with pytest.raises(BudgetExhausted):
        p.evaluate(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        p.evaluate(np.full((1, 3), 1e3))


def test_inf_is_a_valid_worst_value_and_nan_an_error():
    r = run("schwefel_2_22", 1000, 20_000)
    assert r.trace[0][1] == np.inf and np.isfinite(r.best_error)
    nan = Benchmark("nan", "nan", lambda x: np.full(x.shape[0], np.nan), -1, 1, 0.0)
    with pytest.raises(FloatingPointError):
        Problem(nan, 2, 10).evaluate(np.zeros((1, 2)))


def test_repair_regenerates_only_infeasible_coordinates():
    X = np.array([[0.0, 2.0, -3.0], [0.5, 0.5, 0.5]])
    lo, hi = np.full(3, -1.0), np.full(3, 1.0)
    repair_out_of_bounds(X, lo, hi, np.random.default_rng(0))
    assert X[0, 0] == 0.0 and np.all(X[1] == 0.5) and np.all(np.abs(X) <= 1)


def test_antivirus_rule():
    F = np.array([0.0, 1.0, 2.0, 3.0, 100.0, 200.0])  # mean 51: 100 and 200 are worse than average
    for seed in range(200):
        keep, amount = antivirus(F, 2, np.random.default_rng(seed))
        assert keep[:2].all() and (~keep).sum() == amount <= 4
        if amount <= 2:  # only the worst ones die
            assert not keep[6 - amount:].any() and keep[: 6 - amount].all()
        else:  # all worse ones die, then random better common ones
            assert not keep[4:].any()
