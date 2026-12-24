"""VOA-GPU must be statistically indistinguishable from VOA.

The two draw different random numbers, so runs cannot be compared one by one. For each case, the
distributions over 30 runs of three quantities are compared with a Mann-Whitney test (α = 0.001):
the final error, the number of replications (driven by replication, antivirus and cap) and the final
intensity (driven by the exploitation rule). The last two would expose a wrong operator even where
the errors look alike. Seeds are fixed, so the outcome is deterministic.
"""
import numpy as np
import pytest
from scipy import stats

from conftest import DEVICE_DTYPES
from voa import VOA, VOAGPU, BatchProblem, Problem, VOAConfig, get_benchmark

RUNS, DIM, FES = 30, 10, 20_000
CASES = [("sphere", VOAConfig()), ("rastrigin", VOAConfig(n_strong=5, growth_rate_strong=2, growth_rate_common=8)),
         ("rosenbrock", VOAConfig()), ("ackley", VOAConfig(n_strong=5)), ("schwefel_2_26", VOAConfig()),
         ("griewank", VOAConfig()), ("levy", VOAConfig(growth_rate_strong=2))]


def _stats(runs):
    return np.array([(r.best_error, r.iterations, r.history[-1][2]) for r in runs])


def voa(key, cfg):
    return _stats([VOA(cfg).run(Problem(get_benchmark(key), DIM, FES), np.random.default_rng(1000 + s))
                   for s in range(RUNS)])


def voa_gpu(key, cfg, device="cpu", dtype="float64"):
    return _stats(VOAGPU(cfg, device, dtype).run(BatchProblem(get_benchmark(key), DIM, FES, RUNS), 77).runs)


def same_distribution(a, b):
    if np.all(a == a[0]) and np.all(b == b[0]):
        return abs(np.log10(max(a[0], 1e-300)) - np.log10(max(b[0], 1e-300))) < 2
    return stats.mannwhitneyu(a, b).pvalue > 0.001


@pytest.mark.slow
@pytest.mark.parametrize("key,cfg", CASES, ids=[c[0] for c in CASES])
def test_voa_gpu_has_the_distribution_of_voa(key, cfg):
    a, b = voa_gpu(key, cfg), voa(key, cfg)
    for col, what in enumerate(("final error", "replications", "final intensity")):
        assert same_distribution(a[:, col], b[:, col]), (
            f"{key} {what}: VOA-GPU median {np.median(a[:, col]):.3g}, VOA median {np.median(b[:, col]):.3g}")


@pytest.mark.slow
@pytest.mark.parametrize("device,dtype", [p for p in DEVICE_DTYPES if p.values[0] != "cpu"])
def test_accelerators_match_the_cpu(device, dtype):
    """Same distributions on a GPU as on the CPU. In float32 the errors reach a different floor, so
    only the population dynamics (replications, intensity) are compared there."""
    for key, cfg in CASES[:3]:
        cpu, dev = voa_gpu(key, cfg), voa_gpu(key, cfg, device, dtype)
        for col in ((0, 1, 2) if dtype == "float64" else (1, 2)):
            assert same_distribution(dev[:, col], cpu[:, col]), (key, col)
