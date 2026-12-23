import math

import numpy as np
import pytest
import torch

import savoa.benchmarks as ref
import savoa.reference
from conftest import DEVICE_DTYPES
from voa_gpu.benchmarks import BENCHMARKS, FUNCTION_ORDER, BatchObjective, get_benchmark

KEYS = list(BENCHMARKS)


def test_same_suite_and_order_as_the_reference():
    assert set(BENCHMARKS) == set(ref.BENCHMARKS)
    assert FUNCTION_ORDER == savoa.reference.FUNCTION_ORDER


@pytest.mark.parametrize("key", KEYS)
def test_same_domain_and_optimum_as_the_reference(key):
    a, b = BENCHMARKS[key], ref.BENCHMARKS[key]
    assert (a.lower, a.upper, a.shift_safe) == (b.lower, b.upper, b.shift_safe)
    assert a.optimum_location == pytest.approx(b.optimum_location, rel=1e-15)
    for n in (2, 30, 1000):
        assert a.optimum_f(n) == b.optimum_f(n)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("n", [2, 3, 30, 1000])
def test_same_values_as_the_reference_float64(key, n):
    b = BENCHMARKS[key]
    x = np.random.default_rng(n).uniform(b.lower, b.upper, (64 if n < 1000 else 8, n))
    want = ref.BENCHMARKS[key](x)
    got = b(torch.tensor(x, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("key", KEYS)
def test_optimum_value_at_optimum_location(key):
    b = BENCHMARKS[key]
    for n in (2, 30):
        x = torch.full((1, n), b.optimum_location, dtype=torch.float64)
        assert float(b(x)[0]) == pytest.approx(b.optimum_f(n), abs=1e-9)


@pytest.mark.parametrize("device,dtype", DEVICE_DTYPES)
@pytest.mark.parametrize("key", KEYS)
def test_device_values_match_the_reference(device, dtype, key):
    b = BENCHMARKS[key]
    if device == "mps" and b.needs_float64:
        pytest.skip("MPS has no float64")
    dt = getattr(torch, dtype)
    x = np.random.default_rng(7).uniform(b.lower, b.upper, (128, 30))
    want = ref.BENCHMARKS[key](x)
    got = BatchObjective(b, 30, torch.device(device), dt).evaluate(
        torch.tensor(x, dtype=dt, device=device)).cpu().double().numpy()
    tol = 1e-10 if dt == torch.float64 else 5e-4
    assert np.max(np.abs(got - want) / np.maximum(1.0, np.abs(want))) < tol


def test_shifts_and_chunking():
    b = get_benchmark("rastrigin")
    rng = np.random.default_rng(1)
    shifts = rng.uniform(-1, 1, (3, 10))
    rows = rng.uniform(-5, 5, (50, 10))
    run = rng.integers(0, 3, 50)
    obj = BatchObjective(b, 10, torch.device("cpu"), torch.float64, torch.tensor(shifts), chunk_elements=70)
    assert obj.chunk_rows == 7
    got = obj.evaluate(torch.tensor(rows), torch.tensor(run)).numpy()
    np.testing.assert_allclose(got, ref.rastrigin(rows - shifts[run]), rtol=1e-12)


def test_schwefel_2_26_cannot_be_shifted():
    with pytest.raises(ValueError):
        BatchObjective(get_benchmark("schwefel_2_26"), 5, torch.device("cpu"), torch.float64,
                       torch.zeros(1, 5))


def test_weierstrass_is_evaluated_in_float64_even_in_float32_mode():
    b = get_benchmark("weierstrass")
    obj = BatchObjective(b, 30, torch.device("cpu"), torch.float32)
    assert obj.eval_dtype == torch.float64
    zero = obj.evaluate(torch.zeros(1, 30))
    assert zero.dtype == torch.float32 and abs(float(zero[0])) < 1e-9
    # what float32 evaluation would give at the optimum: far from 0
    assert abs(float(b(torch.zeros(1, 30, dtype=torch.float32))[0])) > 1e-3


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_weierstrass_refused_on_mps():
    with pytest.raises(ValueError, match="float64"):
        BatchObjective(get_benchmark("weierstrass"), 30, torch.device("mps"), torch.float32)
