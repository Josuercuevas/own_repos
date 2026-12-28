"""IPOP-CMA-ES (reference, NumPy) and IPOP-CMA-ES-GPU (batched): specification and agreement."""
import numpy as np
import pytest
import torch

from voa.benchmarks import get_benchmark
from voa.cpu import Problem
from voa.experiments import shift_vector
from voa.gpu import BatchProblem
from voa.ipop import IPOPCMAES, default_lambda, strategy_parameters
from voa.ipop_gpu import IPOPGPU, _IPOPBatch


def test_default_parameters():
    assert default_lambda(30) == 14 and default_lambda(100) == 17
    p = strategy_parameters(14, 30)
    assert p["mu"] == 7 and abs(p["w"].sum() - 1) < 1e-15 and np.all(np.diff(p["w"]) < 0)
    assert 0 < p["c1"] + p["cmu"] <= 1


@pytest.mark.parametrize("lam", [14, 28, 224])
def test_batched_parameters_match_reference(lam):
    algo = IPOPGPU(device="cpu")
    b = _IPOPBatch(algo, BatchProblem("sphere", 30, 1000, 2), 0)
    b._params(torch.tensor([lam, 14]), 2 * lam)
    ref = strategy_parameters(lam, 30)
    np.testing.assert_allclose(b.w[0, :ref["mu"]].numpy(), ref["w"], rtol=1e-14)
    assert float(b.w[0, ref["mu"]:].abs().sum()) == 0.0
    for k in ("mueff", "cc", "cs", "c1", "cmu", "damps"):
        assert abs(float(getattr(b, k)[0]) - ref[k]) < 1e-14, k


def test_reference_budget_restarts_and_solution():
    p = Problem(get_benchmark("sphere"), 10, 30_000)
    r = IPOPCMAES().run(p, np.random.default_rng(1))
    assert r.fes == 30_000 and r.best_error < 1e-8
    lams = [h[1] for h in r.history]
    assert lams[0] == default_lambda(10) and all(b == 2 * a for a, b in zip(lams[:-1], lams[1:-1]))


def test_mirror():
    from voa.ipop import mirror
    lo, hi = np.full(6, -5.12), np.full(6, 5.12)
    x = np.array([[-6.0, 0.0, 5.12, 6.0, 25.0, -5.12]])
    np.testing.assert_allclose(mirror(x, lo, hi), [[-4.24, 0.0, 5.12, 4.24, 4.52, -5.12]], atol=1e-12)
    assert np.all(mirror(np.random.default_rng(0).normal(0, 50, (1000, 6)), lo, hi) <= hi)


def test_flat_under_projection_is_solved_with_mirroring():
    # max_i |x_i| at 30D: with sigma0 = 0.3 w nearly every sample leaves the box. Mirroring keeps the
    # landscape informative; every evaluated point is in the domain (Problem raises otherwise).
    p = Problem(get_benchmark("schwefel_2_21"), 30, 100_000)
    assert IPOPCMAES().run(p, np.random.default_rng(0)).best_error < 1e-6


def test_reference_mean_stays_in_box():
    # Shifted Rosenbrock with the optimum near a face.
    f, d = "rosenbrock", 10
    p = Problem(get_benchmark(f), d, 60_000, shift=shift_vector(f, d, 4, 1))
    assert IPOPCMAES().run(p, np.random.default_rng(0)).best_error < 1e-6


def test_batched_budget_reproducible_and_solves():
    prob = BatchProblem("sphere", 10, 30_000, 6)
    a = IPOPGPU(device="cpu").run(prob, 3)
    b = IPOPGPU(device="cpu").run(prob, 3)
    assert all(r.fes == 30_000 for r in a.runs)
    assert np.array_equal(a.best_errors, b.best_errors)
    assert np.all(a.best_errors < 1e-8)


def test_batched_ragged_population_sizes():
    # Rastrigin forces restarts at different times: the batch holds different λ at once.
    algo = IPOPGPU(device="cpu")
    res = algo.run(BatchProblem("rastrigin", 10, 40_000, 8), 5)
    lams = {r.history[-1][1] for r in res.runs}
    assert all(lam % default_lambda(10) == 0 for lam in lams)
    assert 0 < algo.last_fill <= 1


def test_batched_shifted_instances_match_reference_in_distribution():
    f, d, R, B = "elliptic", 10, 8, 40_000
    shifts = np.stack([shift_vector(f, d, r, 2) for r in range(R)])
    g = IPOPGPU(device="cpu").run(BatchProblem(f, d, B, R, shifts), 9).best_errors
    c = [IPOPCMAES().run(Problem(get_benchmark(f), d, B, shift=shifts[r]), np.random.default_rng(r)).best_error
         for r in range(R)]
    assert np.all(g < 1e-8) and np.all(np.array(c) < 1e-8)
