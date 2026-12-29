"""The 16 continuous benchmark functions of the dissertation, written once for NumPy and PyTorch.

Every function maps an array of shape ``(..., n)`` to shape ``(...)``. It works on a NumPy array
(used by VOA on the CPU) and on a PyTorch tensor on any device (used by VOA-GPU), so both
implementations evaluate exactly the same definitions.

Domains, optimum locations and optimum values follow Table 4.4 of the dissertation, and formulas
follow Appendix I-A. Six functions are not defined in the dissertation (``assumed=True``); for them
the standard definition of the cited source (CEC 2005 / 2008 / 2013) is used. docs/DESIGN.md,
Appendix A, lists every definition.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Tuple, Union

import numpy as np
import torch

Array = Union[np.ndarray, torch.Tensor]

#: Exact optimum of Schwefel 2.26 per coordinate (the dissertation rounds f* to 418.9829 per dimension).
SCHWEFEL_226_X = 420.968746359982
SCHWEFEL_226_F = -418.982887272433799807913601398


def _xp(x: Array):
    """The array namespace of ``x``: ``numpy`` or ``torch``."""
    return torch if isinstance(x, torch.Tensor) else np


def _index(x: Array) -> Array:
    """0, 1, ..., n-1 along the last axis of ``x`` (NumPy: integers; PyTorch: dtype/device of ``x``)."""
    n = x.shape[-1]
    if isinstance(x, torch.Tensor):
        return torch.arange(n, device=x.device, dtype=x.dtype)
    return np.arange(n)


def sphere(x: Array) -> Array:
    return (x * x).sum(-1)


def rosenbrock(x: Array) -> Array:
    a, b = x[..., :-1], x[..., 1:]
    return (100.0 * (b - a * a) ** 2 + (a - 1.0) ** 2).sum(-1)


def schwefel_2_26(x: Array) -> Array:
    xp = _xp(x)
    return -(x * xp.sin(xp.sqrt(xp.abs(x)))).sum(-1)


def schwefel_2_21(x: Array) -> Array:
    xp = _xp(x)
    return xp.amax(xp.abs(x), -1)


def schwefel_1_2(x: Array) -> Array:
    return (_xp(x).cumsum(x, -1) ** 2).sum(-1)


def schwefel_2_22(x: Array) -> Array:
    """Σ|x_i| + Π|x_i|. At high dimension the product exceeds the float range (about 1e1300 at
    random points of [-10, 10]^1000) and becomes +inf: a valid, worst value.

    The product can also come out as NaN = 0 * inf: when the running product overflows before it
    meets a zero coordinate, or (in float32, whose range ends near 1e38, and with the parallel
    reductions of a GPU) when one partial product underflows to 0 and another overflows to inf.
    Only those entries are recomputed as exp(Σ log|x_i|), which is exact in both cases
    (log 0 = -inf gives 0); every other value is the plain product, as VOA computes it."""
    xp = _xp(x)
    ax = xp.abs(x)
    prod = ax.prod(-1)
    if xp is np:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            prod = np.where(np.isnan(prod), np.exp(np.log(ax).sum(-1)), prod)
    else:  # no host sync: the fallback is computed for every row and selected where needed
        prod = torch.where(torch.isnan(prod), torch.exp(torch.log(ax).sum(-1)), prod)
    return ax.sum(-1) + prod


def ackley(x: Array) -> Array:
    xp = _xp(x)
    n = x.shape[-1]
    t1 = -20.0 * xp.exp(-0.2 * xp.sqrt((x * x).sum(-1) / n))
    t2 = -xp.exp(xp.cos(2.0 * math.pi * x).sum(-1) / n)
    return t1 + t2 + 20.0 + math.e


def levy(x: Array) -> Array:
    """Levy function, standard form, optimum at (1, ..., 1) (assumed definition)."""
    xp = _xp(x)
    w = 1.0 + (x - 1.0) / 4.0
    w1, wn, wi = w[..., 0], w[..., -1], w[..., :-1]
    body = ((wi - 1.0) ** 2 * (1.0 + 10.0 * xp.sin(math.pi * wi + 1.0) ** 2)).sum(-1)
    return xp.sin(math.pi * w1) ** 2 + body + (wn - 1.0) ** 2 * (1.0 + xp.sin(2.0 * math.pi * wn) ** 2)


def schaffer(x: Array) -> Array:
    """Expanded Schaffer F6 over consecutive pairs with wrap-around (CEC 2005 F14, unshifted;
    assumed definition)."""
    xp = _xp(x)
    y = xp.roll(x, -1, -1)
    s = x * x + y * y
    return (0.5 + (xp.sin(xp.sqrt(s)) ** 2 - 0.5) / (1.0 + 0.001 * s) ** 2).sum(-1)


def griewank(x: Array) -> Array:
    xp = _xp(x)
    i = _index(x) + 1  # 1..n
    return (x * x).sum(-1) / 4000.0 - xp.cos(x / xp.sqrt(i)).prod(-1) + 1.0


def rastrigin(x: Array) -> Array:
    xp = _xp(x)
    return (x * x - 10.0 * xp.cos(2.0 * math.pi * x) + 10.0).sum(-1)


# Weierstrass with a = 0.5, b = 3, k = 0..20 (Appendix I-A).
_W_A, _W_B, _W_KMAX = 0.5, 3.0, 20
_W_AK = _W_A ** np.arange(_W_KMAX + 1)
_W_BK = _W_B ** np.arange(_W_KMAX + 1)
_W_CONST = float(np.sum(_W_AK * np.cos(np.pi * _W_BK)))  # inner sum at x_i = 0


def weierstrass(x: Array) -> Array:
    """Its cos(2π·3^20·(x + 0.5)) has an argument near 1e10: float32 cannot resolve it, so
    VOA-GPU always evaluates this function in float64 (``Benchmark.needs_float64``)."""
    n = x.shape[-1]
    if isinstance(x, torch.Tensor):
        # Accumulate over k instead of building an (..., n, 21) tensor: 21x less memory.
        acc = torch.zeros_like(x)
        for a_k, b_k in zip(_W_AK.tolist(), _W_BK.tolist()):
            acc += a_k * torch.cos(2.0 * math.pi * b_k * (x + 0.5))
        return acc.sum(-1) - n * _W_CONST
    inner = np.cos(2.0 * np.pi * _W_BK * (x[..., None] + 0.5))
    return np.sum(np.sum(inner * _W_AK, axis=-1), axis=-1) - n * _W_CONST


def elliptic(x: Array) -> Array:
    """High-conditioned elliptic, Σ (1e6)^((i-1)/(n-1)) x_i² (CEC 2008/2010; assumed definition)."""
    c = 1e6 ** (_index(x) / max(x.shape[-1] - 1, 1))
    return (c * x * x).sum(-1)


def different_powers(x: Array) -> Array:
    """sqrt(Σ |x_i|^(2 + 4(i-1)/(n-1))) (CEC 2013 F5, unshifted; assumed definition)."""
    xp = _xp(x)
    p = 2.0 + 4.0 * _index(x) / max(x.shape[-1] - 1, 1)
    return xp.sqrt((xp.abs(x) ** p).sum(-1))


def drop_wave(x: Array) -> Array:
    """n-dimensional Drop-Wave, minimum -1 at the origin (assumed definition)."""
    xp = _xp(x)
    s = (x * x).sum(-1)
    return -(1.0 + xp.cos(12.0 * xp.sqrt(s))) / (0.5 * s + 2.0)


def easom(x: Array) -> Array:
    """n-dimensional Easom, minimum -1 at (π, ..., π) (assumed definition)."""
    xp = _xp(x)
    sign = -((-1.0) ** x.shape[-1])
    return sign * xp.cos(x).prod(-1) * xp.exp(-((x - math.pi) ** 2).sum(-1))


@dataclass(frozen=True)
class Benchmark:
    """A benchmark function with its domain [lower, upper]^n and its known optimum.

    The optimum is ``x* = (optimum_location, ..., optimum_location)`` with value
    ``f* = optimum_value_const + optimum_value_per_dim * n``.
    """

    key: str
    title: str
    func: Callable[[Array], Array]
    lower: float
    upper: float
    optimum_location: float
    optimum_value_per_dim: float = 0.0
    optimum_value_const: float = 0.0
    assumed: bool = False  # definition not given in the dissertation
    # f(x - o) keeps the optimum value only if f* is the minimum over all of R^n. Schwefel 2.26
    # has lower values outside [-500, 500], so it cannot be location-shifted.
    shift_safe: bool = True
    needs_float64: bool = False

    def __call__(self, x: Array) -> Array:
        """Evaluate one point (shape (n,)) or a batch (shape (m, n))."""
        if isinstance(x, torch.Tensor):
            return self.func(x)
        x = np.asarray(x, dtype=float)
        out = self.func(np.atleast_2d(x))
        return out[0] if x.ndim == 1 else out

    def optimum_f(self, n: int) -> float:
        """Optimum value f* in dimension ``n``."""
        return self.optimum_value_const + self.optimum_value_per_dim * n

    def optimum_x(self, n: int) -> np.ndarray:
        """Optimum location x* in dimension ``n`` (before any shift)."""
        return np.full(n, self.optimum_location, dtype=float)


_ALL: Tuple[Benchmark, ...] = (
    Benchmark("sphere", "Sphere", sphere, -100, 100, 0.0),
    Benchmark("rosenbrock", "Rosenbrock", rosenbrock, -30, 30, 1.0),
    Benchmark("schwefel_2_26", "Schwefel 2.26", schwefel_2_26, -500, 500, SCHWEFEL_226_X,
              optimum_value_per_dim=SCHWEFEL_226_F, shift_safe=False),
    Benchmark("schwefel_2_21", "Schwefel 2.21", schwefel_2_21, -100, 100, 0.0),
    Benchmark("schwefel_1_2", "Schwefel 1.2", schwefel_1_2, -10, 10, 0.0),
    Benchmark("schwefel_2_22", "Schwefel 2.22", schwefel_2_22, -10, 10, 0.0),
    Benchmark("ackley", "Ackley", ackley, -32, 32, 0.0),
    Benchmark("levy", "Levy", levy, -20, 10, 1.0, assumed=True),
    Benchmark("schaffer", "Schaffer", schaffer, -100, 200, 0.0, assumed=True),
    Benchmark("griewank", "Griewank", griewank, -600, 600, 0.0),
    Benchmark("rastrigin", "Rastrigin", rastrigin, -5.12, 5.12, 0.0),
    Benchmark("weierstrass", "Weierstrass", weierstrass, -0.5, 0.5, 0.0, needs_float64=True),
    Benchmark("elliptic", "Elliptic", elliptic, -100, 100, 0.0, assumed=True),
    Benchmark("different_powers", "Different powers", different_powers, -10, 10, 0.0, assumed=True),
    Benchmark("drop_wave", "Drop wave", drop_wave, -100, 100, 0.0, optimum_value_const=-1.0, assumed=True),
    Benchmark("easom", "Easom", easom, -100, 100, math.pi, optimum_value_const=-1.0, assumed=True),
)

BENCHMARKS: Dict[str, Benchmark] = {b.key: b for b in _ALL}
#: The order of the dissertation's tables.
FUNCTION_ORDER: Tuple[str, ...] = tuple(b.key for b in _ALL)


def get_benchmark(key: str) -> Benchmark:
    """The benchmark registered under ``key`` (e.g. ``"rastrigin"``); raises ``KeyError`` otherwise."""
    try:
        return BENCHMARKS[key]
    except KeyError:
        raise KeyError(f"unknown benchmark {key!r}; choose from {sorted(BENCHMARKS)}") from None


def random_shift(benchmark: Benchmark, n: int, rng: np.random.Generator, fraction: float = 0.8) -> np.ndarray:
    """A location shift ``o`` such that the optimum of ``f(x - o)``, ``x* + o``, lies in the central
    ``fraction`` of the domain (CEC-2005 style). Used to test the origin bias of VOA's operator."""
    if not benchmark.shift_safe:
        raise ValueError(f"{benchmark.key} cannot be location-shifted")
    centre, half = (benchmark.lower + benchmark.upper) / 2.0, fraction * (benchmark.upper - benchmark.lower) / 2.0
    return rng.uniform(centre - half, centre + half, n) - benchmark.optimum_x(n)
