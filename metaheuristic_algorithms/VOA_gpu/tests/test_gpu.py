"""VOA-GPU: its operators against VOA's, and the behaviour of batched runs on every device."""
import numpy as np
import pytest
import torch

from conftest import DEVICE_DTYPES
from voa import VOAGPU, BatchProblem, VOAConfig, get_benchmark, optimize
from voa.cpu import antivirus
from voa.gpu import antivirus_keep, child_parent_index, estimate_bytes_per_run, suggest_batch_runs


def run(key="sphere", n=10, fes=20_000, R=4, seed=0, config=VOAConfig(), device="cpu", dtype="float64",
        shifts=None, **kw):
    return VOAGPU(config, device, dtype, **kw).run(BatchProblem(get_benchmark(key), n, fes, R, shifts), seed)


# ---- operators ---------------------------------------------------------------------------------

@pytest.mark.parametrize("n_strong,gs,gc", [(10, 8, 2), (5, 2, 8), (1, 1, 1), (30, 8, 8)])
def test_child_parent_index_reproduces_the_layout_of_voa(n_strong, gs, gc):
    """VOA: parents = vstack(repeat(X[:s], gs), repeat(X[s:], gc))[:n_children]."""
    rng = np.random.default_rng(0)
    P = rng.integers(1, 60, 16)
    s = np.minimum(P, n_strong)
    full = s * gs + (P - s) * gc
    n_children = np.where(rng.random(16) < 0.3, rng.integers(0, full + 1), full)  # some cut by the budget
    parent, strong, valid = child_parent_index(torch.tensor(P), n_strong, gs, gc, torch.tensor(n_children),
                                               int(n_children.max()) + 5)
    for r in range(16):
        k = int(n_children[r])
        want = np.concatenate([np.repeat(np.arange(s[r]), gs), np.repeat(np.arange(s[r], P[r]), gc)])[:k]
        assert int(valid[r].sum()) == k and bool(valid[r, :k].all())
        np.testing.assert_array_equal(parent[r, :k].numpy(), want)
        np.testing.assert_array_equal(strong[r, :k].numpy(), np.arange(k) < s[r] * gs)


def _brute_force(F, s, amount, keys):
    """VOA's antivirus with its random choice replaced by 'the smallest keys among the better ones'."""
    m = len(F)
    keep = np.ones(m, bool)
    common = np.arange(s, m)
    worse_mask = F[common] >= F.mean()
    worse, better = common[worse_mask], common[~worse_mask]
    if amount == 0:
        return keep
    if worse.size >= amount:
        keep[worse[worse.size - amount:]] = False
    else:
        keep[worse] = False
        keep[better[np.argsort(keys[better], kind="stable")][: amount - worse.size]] = False
    return keep


def test_antivirus_keep_matches_the_rule_exactly():
    rng = np.random.default_rng(3)
    R, M = 40, 70
    for _ in range(20):
        m = rng.integers(2, M + 1, R)
        s = np.minimum(rng.integers(1, 12, R), m)
        F = np.full((R, M), np.nan)
        for r in range(R):  # every 4th row has many ties
            F[r, :m[r]] = np.sort(rng.choice([0.0, 1.0, 2.0, 5.0], m[r]) if r % 4 == 0 else rng.lognormal(0, 2, m[r]))
        amount = np.array([rng.integers(0, m[r] - s[r] + 1) for r in range(R)])
        keys = rng.random((R, M))
        mean = np.array([F[r, :m[r]].mean() for r in range(R)])
        keep = antivirus_keep(*(torch.tensor(a) for a in (F, mean, m, s, amount, keys))).numpy()
        for r in range(R):
            np.testing.assert_array_equal(keep[r, :m[r]], _brute_force(F[r, :m[r]], s[r], amount[r], keys[r]))
            assert not keep[r, m[r]:].any()


def test_antivirus_keep_agrees_with_voa():
    """Same amount -> same victims among the worse-than-average viruses, same number killed."""
    rng = np.random.default_rng(5)
    for trial in range(300):
        m, F = int(rng.integers(2, 80)), None
        s = int(min(rng.integers(1, 12), m))
        F = np.sort(rng.lognormal(0, 2, m))
        keep_voa, amount = antivirus(F, s, np.random.default_rng(trial))
        keep = antivirus_keep(torch.tensor(F[None]), torch.tensor([F.mean()]), torch.tensor([m]), torch.tensor([s]),
                              torch.tensor([amount]), torch.tensor(rng.random((1, m))))[0].numpy()
        worse = F >= F.mean()
        worse[:s] = False
        np.testing.assert_array_equal(keep[worse], keep_voa[worse])
        assert (~keep).sum() == (~keep_voa).sum() == amount


def test_antivirus_random_choice_is_uniform():
    F = np.array([0.0, 1, 1, 1, 1, 1, 1, 100.0])  # amount 3: the worst one + 2 of the 6 better ones
    R = 60_000
    keep = antivirus_keep(torch.tensor(np.tile(F, (R, 1))), torch.full((R,), F.mean(), dtype=torch.float64),
                          torch.full((R,), 8), torch.full((R,), 1), torch.full((R,), 3),
                          torch.rand(R, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64))
    killed = (~keep).numpy().mean(0)
    assert killed[0] == 0 and killed[7] == 1
    np.testing.assert_allclose(killed[1:7], 2 / 6, atol=0.01)


def test_memory_model():
    assert 0 < estimate_bytes_per_run(VOAConfig(), 30, torch.float32) < estimate_bytes_per_run(VOAConfig(), 1000, torch.float64)
    assert suggest_batch_runs(VOAConfig(), 1000, torch.float64, torch.device("cpu"), 30) == 30


# ---- batched runs --------------------------------------------------------------------------------

@pytest.mark.parametrize("fes", [1, 2, 3, 49, 50, 51, 57, 5_000])
def test_every_run_uses_exactly_the_budget(fes):
    res = run(fes=fes, R=3)
    assert [r.fes for r in res.runs] == [fes] * 3 and all(r.trace[-1][0] == fes for r in res.runs)


def test_same_seed_same_batch_different_seed_different_batch():
    a, b, c = run(seed=1), run(seed=1), run(seed=2)
    np.testing.assert_array_equal(a.best_errors, b.best_errors)
    assert [r.trace for r in a.runs] == [r.trace for r in b.runs]
    assert not np.array_equal(a.best_errors, c.best_errors)


def test_runs_of_a_batch_are_independent():
    assert len(set(run(R=6).best_errors.tolist())) == 6


@pytest.mark.parametrize("key", ["sphere", "rastrigin", "schwefel_2_26", "easom", "levy", "weierstrass"])
def test_the_reported_best_is_an_evaluated_point(key):
    b = get_benchmark(key)
    for r in run(key=key, n=8, fes=10_000, R=3).runs:
        assert np.all(r.best_x >= b.lower) and np.all(r.best_x <= b.upper)
        # torch sums Weierstrass in another order than NumPy: equal to ~1e-10, not bit-for-bit
        assert float(b(r.best_x)) == pytest.approx(r.best_f, rel=1e-9, abs=1e-300)
        assert r.best_error == pytest.approx(abs(r.best_f - b.optimum_f(8)))


def test_trace_and_history():
    res = run(key="rosenbrock", fes=30_000, R=3)
    for r in res.runs:
        fes, errs = zip(*r.trace)
        assert list(fes) == sorted(fes) and all(a >= b for a, b in zip(errs, errs[1:]))
        assert all(1 <= pop <= 1000 for _, pop, _ in r.history)
        ints = [i for _, _, i in r.history]
        assert ints == sorted(ints) and ints[0] >= 1


def test_population_cap():
    cfg = VOAConfig(n_initial=20, n_strong=5, growth_rate_strong=8, growth_rate_common=8, max_population=40)
    for r in run(config=cfg, R=4).runs:
        assert all(pop <= 40 for _, pop, _ in r.history)


def test_width_multiple_changes_nothing_but_shapes():
    res = run(R=5, width_multiple=64)
    assert [r.fes for r in res.runs] == [20_000] * 5 and np.median(res.best_errors) < 1e-3


def test_schwefel_2_22_at_1000d_starts_at_inf_and_recovers():
    for dtype in ("float64", "float32"):
        res = run("schwefel_2_22", 1000, 20_000, R=2, dtype=dtype)
        assert all(r.trace[0][1] == np.inf and np.isfinite(r.best_error) for r in res.runs)


def test_shifted_runs_solve_their_own_instance():
    b = get_benchmark("sphere")
    shifts = np.random.default_rng(0).uniform(-50, 50, (3, 5))
    for r, o in zip(run(n=5, R=3, shifts=shifts).runs, shifts):
        assert float(b(r.best_x - o)) == pytest.approx(r.best_f, rel=1e-12, abs=1e-300)


def test_invalid_problems_are_rejected():
    with pytest.raises(ValueError):
        BatchProblem(get_benchmark("sphere"), 5, 100, 3, shifts=np.zeros((2, 5)))
    with pytest.raises(ValueError):
        BatchProblem(get_benchmark("schwefel_2_26"), 5, 100, 1, shifts=np.zeros((1, 5)))


def test_optimize_one_liner():
    res = optimize("sphere", 10, 5_000, seed=3, n_runs=2, device="cpu", n_strong=5)
    assert len(res.runs) == 2 and res.runs[0].config["n_strong"] == 5 and res.seconds > 0


@pytest.mark.parametrize("device,dtype", DEVICE_DTYPES)
def test_every_device_converges_and_reproduces(device, dtype):
    a = run(n=30, fes=30_000, R=8, seed=11, device=device, dtype=dtype)
    b = run(n=30, fes=30_000, R=8, seed=11, device=device, dtype=dtype)
    assert a.device.startswith(device) and a.dtype == dtype
    assert [r.fes for r in a.runs] == [30_000] * 8 and np.median(a.best_errors) < 1e-3
    np.testing.assert_array_equal(a.best_errors, b.best_errors)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_refuses_functions_that_need_float64():
    with pytest.raises(ValueError, match="float64"):
        run("weierstrass", device="mps", dtype="float32")
