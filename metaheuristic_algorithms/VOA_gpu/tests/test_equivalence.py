"""The batched/GPU VOA must be statistically indistinguishable from the CPU reference (savoa.VOA).

Random streams differ, so runs cannot be compared one by one. Instead, for each function, the
distributions over 30 runs are compared: final error, number of replications (driven by the
population dynamics: replication, antivirus, cap) and final intensity (driven by the exploitation
rule). A Mann-Whitney test at alpha = 0.001 must not reject. Seeds are fixed, so the test is
deterministic.
"""
import numpy as np
import pytest
from scipy import stats

import savoa
from conftest import DEVICE_DTYPES
from voa_gpu import BatchedVOA, BatchProblem, VOAConfig, get_benchmark

RUNS, DIM, FES = 30, 10, 20_000
CASES = [("sphere", VOAConfig()), ("rastrigin", VOAConfig(n_strong=5, growth_rate_strong=2, growth_rate_common=8)),
         ("rosenbrock", VOAConfig()), ("ackley", VOAConfig(n_strong=5)), ("schwefel_2_26", VOAConfig()),
         ("griewank", VOAConfig()), ("levy", VOAConfig(growth_rate_strong=2))]


def reference(key, cfg):
    algo = savoa.VOA(savoa.VOAConfig(**cfg.__dict__))
    out = []
    for s in range(RUNS):
        r = algo.run(savoa.Problem(savoa.get_benchmark(key), DIM, FES), np.random.default_rng(1000 + s))
        out.append((r.best_error, r.iterations, r.diagnostics["history(fes,pop,intensity)"][-1][2]))
    return np.array(out)


def batched(key, cfg, device="cpu", dtype="float64"):
    res = BatchedVOA(cfg).run(BatchProblem(get_benchmark(key), DIM, FES, RUNS), 77, device, dtype)
    return np.array([(r.best_error, r.iterations, r.diagnostics["history(fes,pop,intensity)"][-1][2])
                     for r in res.runs])


def same_distribution(a, b):
    if np.all(a == a[0]) and np.all(b == b[0]):
        return a[0] == b[0] or abs(np.log10(max(a[0], 1e-300)) - np.log10(max(b[0], 1e-300))) < 2
    return stats.mannwhitneyu(a, b).pvalue > 0.001


@pytest.mark.slow
@pytest.mark.parametrize("key,cfg", CASES, ids=[c[0] for c in CASES])
def test_same_distribution_as_the_reference(key, cfg):
    ref, ours = reference(key, cfg), batched(key, cfg)
    for col, what in enumerate(("final error", "replications", "final intensity")):
        assert same_distribution(ours[:, col], ref[:, col]), (
            f"{key} {what}: batched median {np.median(ours[:, col]):.3g} vs reference {np.median(ref[:, col]):.3g}")


@pytest.mark.slow
@pytest.mark.parametrize("device,dtype", [p for p in DEVICE_DTYPES if p.values[0] != "cpu"])
def test_accelerator_matches_the_cpu(device, dtype):
    """Same distributions on the GPU as on the CPU (float32 errors are floored at a higher level,
    so only the population dynamics are compared there)."""
    for key, cfg in CASES[:3]:
        cpu, dev = batched(key, cfg), batched(key, cfg, device, dtype)
        cols = (0, 1, 2) if dtype == "float64" else (1, 2)
        for col in cols:
            assert same_distribution(dev[:, col], cpu[:, col]), (key, col)
