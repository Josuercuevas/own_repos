"""Fixed-population baselines (GA, PSO, DE, ABC): reference vs. batched, budgets, operators."""
import numpy as np
import pytest
import torch
from scipy.stats import mannwhitneyu

from voa.baselines import BASELINES, distinct_indices, first_per_group
from voa.baselines_gpu import BATCHED_BASELINES, _State, ABCGPU
from voa.benchmarks import get_benchmark
from voa.cpu import Problem
from voa.gpu import BatchProblem

NAMES = sorted(BASELINES)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("budget", [1, 57, 3_001])
def test_reference_spends_exact_budget(name, budget):
    p = Problem(get_benchmark("rastrigin"), 5, budget)
    r = BASELINES[name]().run(p, np.random.default_rng(0))
    assert r.fes == budget and np.isfinite(r.best_error)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("budget", [1, 57, 3_001])
def test_batched_spends_exact_budget_and_reproduces(name, budget):
    problem = BatchProblem(get_benchmark("rastrigin"), 5, budget, 3)
    a = BATCHED_BASELINES[name](device="cpu").run(problem, 11)
    b = BATCHED_BASELINES[name](device="cpu").run(problem, 11)
    assert all(r.fes == budget for r in a.runs)
    np.testing.assert_array_equal(a.best_errors, b.best_errors)
    for r in a.runs:   # the reported best point evaluates to the reported value
        assert abs(float(get_benchmark("rastrigin").func(np.asarray(r.best_x)[None])[0]) - r.best_f) < 1e-9


def test_distinct_indices_are_distinct_and_uniform():
    rng = np.random.default_rng(0)
    i = rng.integers(0, 6, 60_000)
    r = distinct_indices(rng, 6, i, 3)
    allv = np.column_stack([i, r])
    assert all(len(set(row)) == 4 for row in allv[:2000])
    # r1 given i = 0 is uniform over {1..5}
    counts = np.bincount(r[i == 0, 0], minlength=6)[1:]
    assert counts.min() > 0.9 * counts.mean()
    # batched version: same properties
    st = _State(ABCGPU(device="cpu"), BatchProblem(get_benchmark("sphere"), 5, 100, 2), 0)
    it = torch.randint(0, 6, (2, 30_000))
    rt = st.distinct(6, it, 3)
    allt = torch.cat([it.unsqueeze(-1), rt], -1).reshape(-1, 4)
    assert all(len(set(row.tolist())) == 4 for row in allt[:2000])


def test_first_per_group():
    tgt = np.array([2, 0, 2, 1, 0, 2])
    F = np.array([5.0, 1.0, 3.0, 7.0, 1.0, 3.0])
    # target 2: best F = 3 at indices 2 and 5 -> the lower index; target 0: tie at 1 and 4 -> 1
    assert first_per_group(tgt, F).tolist() == [False, True, True, True, False, False]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("function", ["sphere", "rastrigin"])
def test_batched_matches_reference_distribution(name, function):
    d, fes, n = 10, 6_000, 30
    ref = [BASELINES[name]().run(Problem(get_benchmark(function), d, fes), np.random.default_rng(100 + r)).best_error
           for r in range(n)]
    bat = BATCHED_BASELINES[name](device="cpu").run(BatchProblem(get_benchmark(function), d, fes, n), 3).best_errors
    assert mannwhitneyu(ref, bat).pvalue > 0.001
