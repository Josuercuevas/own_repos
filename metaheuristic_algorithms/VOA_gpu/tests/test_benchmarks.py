"""One definition per benchmark serves NumPy (VOA) and PyTorch (VOA-GPU)."""
import json
import platform
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import DEVICE_DTYPES
from voa.benchmarks import BENCHMARKS, FUNCTION_ORDER, get_benchmark, random_shift

KEYS = list(BENCHMARKS)
FROZEN = json.loads((Path(__file__).parent / "data" / "benchmark_values.json").read_text())
# Recorded on an Apple Silicon Mac: bit-identical there. Elsewhere NumPy's vectorised sin/cos/exp may
# differ in the last bit (e.g. AVX-512 on x86), so other platforms check agreement to 1e-12.
SAME_PLATFORM_AS_FROZEN = platform.system() == "Darwin" and platform.machine() == "arm64"


def test_suite_and_order():
    assert len(BENCHMARKS) == 16 and FUNCTION_ORDER[0] == "sphere" and FUNCTION_ORDER[-1] == "easom"
    with pytest.raises(KeyError):
        get_benchmark("nope")


@pytest.mark.parametrize("case", sorted(FROZEN))
def test_numpy_values_are_bit_identical_to_the_frozen_definitions(case):
    """Values computed with the definitions VOA used before the code was restructured."""
    key, _ = case.split("|")
    x, want = np.array(FROZEN[case]["x"]), np.array(FROZEN[case]["f"])
    if SAME_PLATFORM_AS_FROZEN:
        np.testing.assert_array_equal(BENCHMARKS[key](x), want)
    else:
        np.testing.assert_allclose(BENCHMARKS[key](x), want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("n", [2, 3, 30, 1000])
def test_pytorch_matches_numpy(key, n):
    b = BENCHMARKS[key]
    x = np.random.default_rng(n).uniform(b.lower, b.upper, (64 if n < 1000 else 8, n))
    with np.errstate(over="ignore"):
        want = b(x)
    got = b(torch.tensor(x, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("key", KEYS)
def test_optimum_value_at_the_optimum(key):
    b = BENCHMARKS[key]
    for n in (2, 30):
        assert float(b(b.optimum_x(n))) == pytest.approx(b.optimum_f(n), abs=1e-9)


@pytest.mark.parametrize("device,dtype", DEVICE_DTYPES)
@pytest.mark.parametrize("key", KEYS)
def test_every_device_computes_the_same_values(device, dtype, key):
    b = BENCHMARKS[key]
    dt = torch.float64 if b.needs_float64 else getattr(torch, dtype)
    if device == "mps" and dt == torch.float64:
        pytest.skip("MPS has no float64")
    x = np.random.default_rng(7).uniform(b.lower, b.upper, (128, 30))
    got = b(torch.tensor(x, dtype=dt, device=device)).cpu().double().numpy()
    tol = 1e-10 if dt == torch.float64 else 5e-4
    assert np.max(np.abs(got - b(x)) / np.maximum(1.0, np.abs(b(x)))) < tol


def test_weierstrass_needs_float64():
    """In float32 the term cos(2π·3^20·(x+0.5)) is noise: the value at the optimum is far from 0."""
    b = get_benchmark("weierstrass")
    assert b.needs_float64
    assert abs(float(b(torch.zeros(1, 30, dtype=torch.float32))[0])) > 1e-3
    assert abs(float(b(torch.zeros(1, 30, dtype=torch.float64))[0])) < 1e-9


def test_schwefel_2_22_overflows_to_inf_not_nan():
    b = get_benchmark("schwefel_2_22")
    x = np.full((1, 1000), 9.0)
    with np.errstate(over="ignore"):
        assert b(x)[0] == np.inf
    x[0, -1] = 0.0  # the running product overflows before it meets the zero: exact product is 0
    with np.errstate(over="ignore", invalid="ignore"):
        assert b(x)[0] == pytest.approx(9.0 * 999)
    assert float(b(torch.tensor(x))[0]) == pytest.approx(9.0 * 999)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_schwefel_2_22_never_returns_nan(dtype):
    """float32 at 1000D on a T4: partial products that underflow to 0 and others that overflow to
    inf gave 0 * inf = NaN in 10 of 30 runs. Rows that mix tiny and large coordinates, in any order."""
    b = get_benchmark("schwefel_2_22")
    g = torch.Generator().manual_seed(0)
    big = torch.rand(256, 1000, generator=g) < 0.5
    x = torch.where(big, torch.full((256, 1000), 9.0), torch.full((256, 1000), 1e-30)).to(dtype)
    x[::7, 3] = 0.0
    f = b(x)
    assert not torch.isnan(f).any()
    # where the product is NaN-prone, the value equals Σ|x| + exp(Σ log|x|) computed in float64
    want = x.double().abs().sum(-1) + torch.exp(torch.log(x.double().abs()).sum(-1))
    finite = torch.isfinite(want) & torch.isfinite(f)
    torch.testing.assert_close(f[finite].double(), want[finite], rtol=1e-4, atol=0)


def test_random_shift_keeps_the_optimum_inside_the_domain():
    rng = np.random.default_rng(0)
    for key in KEYS:
        b = BENCHMARKS[key]
        if not b.shift_safe:
            with pytest.raises(ValueError):
                random_shift(b, 5, rng)
            continue
        moved = b.optimum_x(30) + random_shift(b, 30, rng)
        assert np.all(moved >= b.lower) and np.all(moved <= b.upper)
