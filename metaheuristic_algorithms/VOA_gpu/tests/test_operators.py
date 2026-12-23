import numpy as np
import pytest
import torch

from savoa.operators import antivirus as ref_antivirus
from voa_gpu.voa import (VOAConfig, antivirus_keep, checkpoint_crossings, child_parent_index,
                         estimate_bytes_per_run, suggest_batch_runs)


def reference_parents(P, n_strong, gs, gc, n_children):
    """Row order of the reference: vstack([repeat(X[:s], gs), repeat(X[s:], gc)])[:n_children]."""
    s = min(n_strong, P)
    idx = np.concatenate([np.repeat(np.arange(s), gs), np.repeat(np.arange(s, P), gc)])
    strong = np.concatenate([np.ones(s * gs, bool), np.zeros((P - s) * gc, bool)])
    return idx[:n_children], strong[:n_children]


@pytest.mark.parametrize("n_strong,gs,gc", [(10, 8, 2), (5, 2, 8), (1, 1, 1), (30, 8, 8)])
def test_child_parent_index_matches_reference_layout(n_strong, gs, gc):
    rng = np.random.default_rng(0)
    P = rng.integers(1, 60, 16)
    full = np.minimum(P, n_strong) * gs + (P - np.minimum(P, n_strong)) * gc
    n_children = np.where(rng.random(16) < 0.3, rng.integers(0, full + 1), full)  # some truncated
    width = int(n_children.max()) + 5
    parent, strong, valid = child_parent_index(torch.tensor(P), n_strong, gs, gc, torch.tensor(n_children), width)
    for r in range(16):
        want_p, want_s = reference_parents(int(P[r]), n_strong, gs, gc, int(n_children[r]))
        k = int(n_children[r])
        assert valid[r].sum() == k and bool(valid[r, :k].all())
        np.testing.assert_array_equal(parent[r, :k].numpy(), want_p)
        np.testing.assert_array_equal(strong[r, :k].numpy(), want_s)


def brute_force_antivirus(F, s, amount, keys):
    """savoa.operators.antivirus with rng.choice replaced by 'smallest keys among the better ones'."""
    m = len(F)
    keep = np.ones(m, bool)
    if amount == 0:
        return keep
    common = np.arange(s, m)
    worse_mask = F[common] >= F.mean()
    worse, better = common[worse_mask], common[~worse_mask]
    if worse.size >= amount:
        kill = worse[worse.size - amount:]
    else:
        extra = better[np.argsort(keys[better], kind="stable")][: amount - worse.size]
        kill = np.concatenate([worse, extra])
    keep[kill] = False
    return keep


def _batch(rng, R=40, M=70):
    m = rng.integers(2, M + 1, R)
    s = np.minimum(rng.integers(1, 12, R), m)
    F = np.full((R, M), np.inf)
    for r in range(R):
        vals = np.sort(rng.choice([0.0, 1.0, 2.0, 5.0], m[r]) if r % 4 == 0 else rng.lognormal(0, 2, m[r]))
        F[r, :m[r]] = vals
    amount = np.array([rng.integers(0, m[r] - s[r] + 1) for r in range(R)])
    keys = rng.random((R, M))
    mean = np.array([F[r, :m[r]].mean() for r in range(R)])
    return F, m, s, amount, keys, mean


def test_antivirus_matches_brute_force_exactly():
    rng = np.random.default_rng(3)
    for _ in range(20):
        F, m, s, amount, keys, mean = _batch(rng)
        keep = antivirus_keep(torch.tensor(F), torch.tensor(mean), torch.tensor(m), torch.tensor(s),
                              torch.tensor(amount), torch.tensor(keys)).numpy()
        for r in range(len(m)):
            want = brute_force_antivirus(F[r, :m[r]], s[r], amount[r], keys[r])
            np.testing.assert_array_equal(keep[r, :m[r]], want)
            assert not keep[r, m[r]:].any()
            assert keep[r, :s[r]].all()  # strong viruses survive
            assert (~keep[r, :m[r]]).sum() == amount[r]


def test_antivirus_agrees_with_savoa_operator():
    """Same amount -> same victims among the worse-than-average viruses, same number of better ones."""
    rng = np.random.default_rng(5)
    for trial in range(300):
        m = int(rng.integers(2, 80))
        s = int(min(rng.integers(1, 12), m))
        F = np.sort(rng.lognormal(0, 2, m))
        keep_ref, amount = ref_antivirus(F, s, np.random.default_rng(trial))
        keep = antivirus_keep(torch.tensor(F[None]), torch.tensor([F.mean()]), torch.tensor([m]),
                              torch.tensor([s]), torch.tensor([amount]), torch.tensor(rng.random((1, m))))[0].numpy()
        worse = F >= F.mean()
        worse[:s] = False
        np.testing.assert_array_equal(keep[worse], keep_ref[worse])
        assert (~keep).sum() == (~keep_ref).sum() == amount


def test_antivirus_random_choice_is_uniform_among_better():
    # 1 strong, 6 better-than-average common, 1 very bad: amount 3 kills the bad one + 2 of 6 at random
    F = np.array([0.0, 1, 1, 1, 1, 1, 1, 100.0])
    R = 60_000
    keep = antivirus_keep(torch.tensor(np.tile(F, (R, 1))), torch.full((R,), F.mean(), dtype=torch.float64),
                          torch.full((R,), 8), torch.full((R,), 1), torch.full((R,), 3),
                          torch.rand(R, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64))
    killed = (~keep).numpy().mean(0)
    assert killed[0] == 0 and killed[7] == 1
    np.testing.assert_allclose(killed[1:7], 2 / 6, atol=0.01)


def test_checkpoint_crossings():
    cps = torch.tensor([1, 2, 5, 10])
    got = checkpoint_crossings(cps, torch.tensor([0, 2, 9]), torch.tensor([5, 2, 10]))
    assert got.tolist() == [[True, True, True, False], [False] * 4, [False, False, False, True]]


def test_memory_estimate():
    small = estimate_bytes_per_run(VOAConfig(), 30, torch.float32)
    big = estimate_bytes_per_run(VOAConfig(), 1000, torch.float64)
    assert 0 < small < big
    assert suggest_batch_runs(VOAConfig(), 1000, torch.float64, torch.device("cpu"), 30) == 30
