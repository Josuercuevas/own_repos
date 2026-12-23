import dataclasses

import numpy as np
import pytest
import torch

import savoa
from conftest import DEVICE_DTYPES
from voa_gpu import BatchedVOA, BatchProblem, VOAConfig, get_benchmark, optimize


def run(key="sphere", n=10, fes=20_000, R=4, seed=0, config=VOAConfig(), device="cpu", dtype="float64",
        shifts=None, **kw):
    return BatchedVOA(config, **kw).run(BatchProblem(get_benchmark(key), n, fes, R, shifts=shifts), seed,
                                        device, dtype)


def test_config_is_identical_to_the_reference():
    ours = {f.name: f.default for f in dataclasses.fields(VOAConfig)}
    theirs = {f.name: f.default for f in dataclasses.fields(savoa.VOAConfig)}
    assert ours == theirs
    with pytest.raises(ValueError):
        VOAConfig(n_strong=0)
    with pytest.raises(ValueError):
        VOAConfig(max_population=10)


@pytest.mark.parametrize("fes", [1, 2, 3, 49, 50, 51, 57, 5_000])
def test_uses_exactly_the_budget(fes):
    res = run(fes=fes, R=3)
    assert [r.fes for r in res.runs] == [fes] * 3
    assert all(r.trace[-1][0] == fes for r in res.runs)


def test_same_seed_same_result_different_seed_different_result():
    a, b, c = run(seed=1), run(seed=1), run(seed=2)
    np.testing.assert_array_equal(a.best_errors, b.best_errors)
    assert [r.trace for r in a.runs] == [r.trace for r in b.runs]
    assert not np.array_equal(a.best_errors, c.best_errors)


def test_runs_in_a_batch_are_independent():
    res = run(R=6)
    assert len(set(res.best_errors.tolist())) == 6


@pytest.mark.parametrize("key", ["sphere", "rastrigin", "schwefel_2_26", "easom", "levy", "weierstrass"])
def test_reported_best_is_a_real_evaluated_point(key):
    res = run(key=key, n=8, fes=10_000, R=3)
    b = get_benchmark(key)
    for r in res.runs:
        assert np.all(r.best_x >= b.lower) and np.all(r.best_x <= b.upper)
        f = float(b(torch.tensor(r.best_x[None]))[0])
        assert f == pytest.approx(r.best_f, rel=1e-12, abs=1e-300)
        assert r.best_error == pytest.approx(abs(r.best_f - b.optimum_f(8)))


def test_trace_and_history():
    res = run(key="rosenbrock", fes=30_000, R=3)
    cps = BatchProblem(get_benchmark("rosenbrock"), 10, 30_000).checkpoints()
    for r in res.runs:
        fes = [f for f, _ in r.trace]
        errs = [e for _, e in r.trace]
        assert len(r.trace) == len(cps)
        assert all(f >= c for f, c in zip(fes, cps)) and fes == sorted(fes)
        assert all(a >= b for a, b in zip(errs, errs[1:]))  # best-so-far never gets worse
        hist = r.diagnostics["history(fes,pop,intensity)"]
        assert hist and all(1 <= pop <= 1000 for _, pop, _ in hist)
        ints = [i for _, _, i in hist]
        assert ints == sorted(ints) and ints[0] >= 1


def test_population_cap_is_applied():
    cfg = VOAConfig(n_initial=20, n_strong=5, growth_rate_strong=8, growth_rate_common=8, max_population=40)
    res = run(config=cfg, fes=20_000, R=4)
    for r in res.runs:
        assert all(pop <= 40 for _, pop, _ in r.diagnostics["history(fes,pop,intensity)"])


def test_width_multiple_keeps_every_invariant():
    res = run(fes=20_000, R=5, width_multiple=64)
    assert [r.fes for r in res.runs] == [20_000] * 5
    assert np.median(res.best_errors) < 1e-3


def test_shifted_runs_solve_their_own_instance():
    b = get_benchmark("sphere")
    shifts = np.random.default_rng(0).uniform(-50, 50, (3, 5))
    res = run(n=5, fes=20_000, R=3, shifts=shifts)
    for r, o in zip(res.runs, shifts):
        assert float(b(torch.tensor(r.best_x[None] - o))[0]) == pytest.approx(r.best_f, rel=1e-12, abs=1e-300)
        # no closeness check: VOA's relative operator x +/- r*x is biased toward 0 (savoa
        # SPECIFICATION.md 3.8), and the reference does not find these moved optima either


def test_wrong_shift_shape_is_rejected():
    with pytest.raises(ValueError):
        BatchProblem(get_benchmark("sphere"), 5, 100, 3, shifts=np.zeros((2, 5)))


def test_optimize_one_liner():
    res = optimize("sphere", 10, 5_000, seed=3, n_runs=2, device="cpu", n_strong=5)
    assert len(res.runs) == 2 and res.runs[0].diagnostics["config"]["n_strong"] == 5
    assert res.seconds > 0


@pytest.mark.parametrize("device,dtype", DEVICE_DTYPES)
def test_every_device_converges_and_is_reproducible(device, dtype):
    a = run(key="sphere", n=30, fes=30_000, R=8, seed=11, device=device, dtype=dtype)
    b = run(key="sphere", n=30, fes=30_000, R=8, seed=11, device=device, dtype=dtype)
    assert a.device.startswith(device) and a.dtype == dtype
    assert [r.fes for r in a.runs] == [30_000] * 8
    assert np.median(a.best_errors) < 1e-3
    np.testing.assert_array_equal(a.best_errors, b.best_errors)
