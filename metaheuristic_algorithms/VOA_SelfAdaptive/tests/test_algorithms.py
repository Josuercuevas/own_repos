import math

import numpy as np
import pytest

from savoa import VOA, Problem, SaVOA, SaVOAConfig, VOAConfig, get_benchmark, optimize

HIST = "history(fes,pop,S,gr_strong,gr_common,median_delta)"


def run(algo, key="sphere", n=10, fes=20_000, seed=0):
    return algo.run(Problem(get_benchmark(key), n, fes), np.random.default_rng(seed))


@pytest.mark.parametrize("make", [lambda: SaVOA(), lambda: SaVOA(SaVOAConfig(delta_update="literal")),
                                  lambda: VOA()])
def test_same_seed_same_result_different_seed_different_result(make):
    a, b, c = run(make(), seed=1), run(make(), seed=1), run(make(), seed=2)
    assert a.best_f == b.best_f and np.array_equal(a.best_x, b.best_x) and a.trace == b.trace
    assert a.best_f != c.best_f


@pytest.mark.parametrize("make", [lambda: SaVOA(), lambda: VOA()])
@pytest.mark.parametrize("fes", [1, 2, 3, 57, 5_000])
def test_uses_exactly_the_budget(make, fes):
    r = run(make(), fes=fes)
    assert r.fes == fes


@pytest.mark.parametrize("key", ["sphere", "rastrigin", "schwefel_2_26", "easom"])
def test_savoa_parameters_stay_in_their_documented_ranges(key):
    r = run(SaVOA(), key=key, fes=30_000)
    for _, pop, S, gs, gc, delta in r.diagnostics[HIST]:
        assert 1 <= S <= pop <= 1000
        assert 1 <= gs <= 10 and 1 <= gc <= 10
        assert delta > 0


def test_growth_rate_rule_next_trigger_and_immediate():
    nt = SaVOA(SaVOAConfig(growth_reset="next_trigger"))
    assert nt._update_growth(1, killed=5, pop_before=10) == math.ceil(1 * 1.5)
    assert nt._update_growth(6, killed=10, pop_before=10) == 10  # capped at 10, kept
    assert nt._update_growth(10, killed=0, pop_before=10) == 1  # reset on the next trigger
    im = SaVOA(SaVOAConfig(growth_reset="immediate"))
    assert im._update_growth(6, killed=10, pop_before=10) == 1
    assert im._update_growth(3, killed=0, pop_before=10) == 3


def test_delta_updates():
    rng = np.random.default_rng(0)
    D = np.full((50, 30), 0.5)
    ln = SaVOA(SaVOAConfig(delta_update="lognormal"))._update_delta(D, rng)
    assert np.all(ln > 0) and not np.allclose(ln, D)
    # log-normal with E[log factor] = 0: geometric mean stays near the start value
    assert abs(np.mean(np.log(ln / D))) < 0.05
    lit = SaVOA(SaVOAConfig(delta_update="literal"))._update_delta(D, rng)
    assert np.all(lit > D), "Eq. (5-6) as printed adds a positive term, so delta can only grow"


def test_savoa_makes_progress_on_sphere():
    r = run(SaVOA(), n=10, fes=50_000)
    assert r.best_error < 1e-3


def test_voa_makes_progress_on_sphere():
    r = run(VOA(VOAConfig()), n=10, fes=50_000)
    assert r.best_error < 1e-3


@pytest.mark.parametrize("kwargs", [dict(delta_update="x"), dict(growth_reset="x"), dict(n_initial=1),
                                    dict(initial_delta=0.0), dict(initial_growth_rate=10)])
def test_invalid_savoa_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SaVOAConfig(**kwargs)


def test_optimize_entry_point():
    r = optimize("ackley", 5, 2_000, seed=3)
    assert r.fes == 2_000 and r.algorithm == "SaVOA[lognormal]"


def test_eq_5_1_and_5_2_ceilings_are_exact():
    from savoa.savoa import ceil_div
    # S=7, pop 7 -> 1: exact value 7 * (1 + (1-7)/7) = 1; float arithmetic gives 1.0000000000000004
    assert ceil_div(7 * (7 + 1 - 7), 7) == 1
    for S in range(1, 40):
        for pp in range(1, 120):
            for pa in range(1, 120):
                M = max(pp, pa)
                exact = S * (M + pa - pp)
                assert ceil_div(exact, M) * M >= exact > (ceil_div(exact, M) - 1) * M
