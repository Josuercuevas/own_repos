"""The 16 continuous benchmark functions of the dissertation (Tables 4.4, 5.3, 5.6, 5.9), NumPy.

Every function is vectorised: it takes an array of shape ``(m, n)`` (m candidate solutions of
dimension n) and returns shape ``(m,)``. Domains, optimum locations and optimum values follow
Table 4.4 of the dissertation. Formulas follow Appendix I-A where the dissertation gives them;
for the functions the dissertation does not define (marked ``assumed`` below) the standard
definition from the cited sources (CEC 2005 / CEC 2008 / CEC 2013) is used. See
docs/SPECIFICATION.md for the details of every assumption.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

ArrayFn = Callable[[np.ndarray], np.ndarray]

# Exact optimum of Schwefel 2.26 per dimension (the dissertation rounds it to 418.9829).
SCHWEFEL_226_X = 420.968746359982
SCHWEFEL_226_F = -418.982887272433799807913601398


def sphere(x: np.ndarray) -> np.ndarray:
    return np.sum(x * x, axis=-1)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    a, b = x[..., :-1], x[..., 1:]
    return np.sum(100.0 * (b - a * a) ** 2 + (a - 1.0) ** 2, axis=-1)


def schwefel_2_26(x: np.ndarray) -> np.ndarray:
    return -np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=-1)


def schwefel_2_21(x: np.ndarray) -> np.ndarray:
    return np.max(np.abs(x), axis=-1)


def schwefel_1_2(x: np.ndarray) -> np.ndarray:
    return np.sum(np.cumsum(x, axis=-1) ** 2, axis=-1)


def schwefel_2_22(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return np.sum(ax, axis=-1) + np.prod(ax, axis=-1)


def ackley(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x * x, axis=-1) / n))
    t2 = -np.exp(np.sum(np.cos(2.0 * np.pi * x), axis=-1) / n)
    return t1 + t2 + 20.0 + np.e


def levy(x: np.ndarray) -> np.ndarray:
    """Levy function (standard form, optimum at (1, ..., 1)); assumed definition."""
    w = 1.0 + (x - 1.0) / 4.0
    w1, wn, wi = w[..., 0], w[..., -1], w[..., :-1]
    body = np.sum((wi - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * wi + 1.0) ** 2), axis=-1)
    return np.sin(np.pi * w1) ** 2 + body + (wn - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * wn) ** 2)


def schaffer(x: np.ndarray) -> np.ndarray:
    """Expanded Schaffer F6 (CEC 2005, F14 without shift/rotation); assumed definition."""
    y = np.roll(x, -1, axis=-1)
    s = x * x + y * y
    return np.sum(0.5 + (np.sin(np.sqrt(s)) ** 2 - 0.5) / (1.0 + 0.001 * s) ** 2, axis=-1)


def griewank(x: np.ndarray) -> np.ndarray:
    i = np.arange(1, x.shape[-1] + 1)
    return np.sum(x * x, axis=-1) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)), axis=-1) + 1.0


def rastrigin(x: np.ndarray) -> np.ndarray:
    return np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x) + 10.0, axis=-1)


_W_A, _W_B, _W_KMAX = 0.5, 3.0, 20
_W_AK = _W_A ** np.arange(_W_KMAX + 1)
_W_BK = _W_B ** np.arange(_W_KMAX + 1)
_W_CONST = float(np.sum(_W_AK * np.cos(np.pi * _W_BK)))  # inner sum at x_i = 0


def weierstrass(x: np.ndarray) -> np.ndarray:
    """Weierstrass (Appendix I-A, a=0.5, b=3, kmax=20, k = 0..kmax)."""
    n = x.shape[-1]
    inner = np.cos(2.0 * np.pi * _W_BK * (x[..., None] + 0.5))  # (..., n, k)
    return np.sum(np.sum(inner * _W_AK, axis=-1), axis=-1) - n * _W_CONST


def elliptic(x: np.ndarray) -> np.ndarray:
    """High-conditioned elliptic (CEC 2008/2010, without shift); assumed definition."""
    n = x.shape[-1]
    c = 1e6 ** (np.arange(n) / max(n - 1, 1))
    return np.sum(c * x * x, axis=-1)


def different_powers(x: np.ndarray) -> np.ndarray:
    """Different powers (CEC 2013, F5 without shift); assumed definition."""
    n = x.shape[-1]
    p = 2.0 + 4.0 * np.arange(n) / max(n - 1, 1)
    return np.sqrt(np.sum(np.abs(x) ** p, axis=-1))


def drop_wave(x: np.ndarray) -> np.ndarray:
    """n-dimensional Drop-Wave, minimum -1 at the origin; assumed definition."""
    s = np.sum(x * x, axis=-1)
    return -(1.0 + np.cos(12.0 * np.sqrt(s))) / (0.5 * s + 2.0)


def easom(x: np.ndarray) -> np.ndarray:
    """n-dimensional Easom, minimum -1 at (pi, ..., pi); assumed definition."""
    n = x.shape[-1]
    sign = -((-1.0) ** n)
    return sign * np.prod(np.cos(x), axis=-1) * np.exp(-np.sum((x - np.pi) ** 2, axis=-1))


@dataclass(frozen=True)
class Benchmark:
    """A benchmark function together with its domain and known optimum."""

    key: str
    title: str
    func: ArrayFn
    lower: float
    upper: float
    optimum_location: float  # every coordinate of x* has this value
    optimum_value_per_dim: float = 0.0  # f* = value_per_dim * n  (Schwefel 2.26)
    optimum_value_const: float = 0.0  # f* = const  (Drop wave, Easom)
    assumed_definition: bool = False
    # True when f* is the minimum over all of R^n, so f(x - o) keeps the same optimum value.
    # Schwefel 2.26 has lower values outside [-500, 500] and therefore cannot be shifted.
    shift_safe: bool = True

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        single = x.ndim == 1
        out = self.func(np.atleast_2d(x))
        return out[0] if single else out

    def optimum_x(self, n: int) -> np.ndarray:
        return np.full(n, self.optimum_location, dtype=float)

    def optimum_f(self, n: int) -> float:
        return self.optimum_value_const + self.optimum_value_per_dim * n


_BENCHMARKS: Tuple[Benchmark, ...] = (
    Benchmark("sphere", "Sphere", sphere, -100, 100, 0.0),
    Benchmark("rosenbrock", "Rosenbrock", rosenbrock, -30, 30, 1.0),
    Benchmark("schwefel_2_26", "Schwefel 2.26", schwefel_2_26, -500, 500, SCHWEFEL_226_X,
              optimum_value_per_dim=SCHWEFEL_226_F, shift_safe=False),
    Benchmark("schwefel_2_21", "Schwefel 2.21", schwefel_2_21, -100, 100, 0.0),
    Benchmark("schwefel_1_2", "Schwefel 1.2", schwefel_1_2, -10, 10, 0.0),
    Benchmark("schwefel_2_22", "Schwefel 2.22", schwefel_2_22, -10, 10, 0.0),
    Benchmark("ackley", "Ackley", ackley, -32, 32, 0.0),
    Benchmark("levy", "Levy", levy, -20, 10, 1.0, assumed_definition=True),
    Benchmark("schaffer", "Schaffer", schaffer, -100, 200, 0.0, assumed_definition=True),
    Benchmark("griewank", "Griewank", griewank, -600, 600, 0.0),
    Benchmark("rastrigin", "Rastrigin", rastrigin, -5.12, 5.12, 0.0),
    Benchmark("weierstrass", "Weierstrass", weierstrass, -0.5, 0.5, 0.0),
    Benchmark("elliptic", "Elliptic", elliptic, -100, 100, 0.0, assumed_definition=True),
    Benchmark("different_powers", "Different powers", different_powers, -10, 10, 0.0,
              assumed_definition=True),
    Benchmark("drop_wave", "Drop wave", drop_wave, -100, 100, 0.0, optimum_value_const=-1.0,
              assumed_definition=True),
    Benchmark("easom", "Easom's", easom, -100, 100, np.pi, optimum_value_const=-1.0,
              assumed_definition=True),
)

BENCHMARKS: Dict[str, Benchmark] = {b.key: b for b in _BENCHMARKS}


def get_benchmark(key: str) -> Benchmark:
    try:
        return BENCHMARKS[key]
    except KeyError:
        raise KeyError(f"unknown benchmark {key!r}; choose from {sorted(BENCHMARKS)}") from None


def random_shift(benchmark: Benchmark, n: int, rng: np.random.Generator,
                 fraction: float = 0.8) -> np.ndarray:
    """A location shift ``o`` such that the shifted optimum ``x* + o`` stays inside
    ``fraction`` of the domain (CEC-2005 style ``f(x - o)``). Used to test origin bias."""
    if not benchmark.shift_safe:
        raise ValueError(f"{benchmark.key} cannot be location-shifted: its minimum over R^n is "
                         "below the in-domain optimum, so f* would no longer be the optimum")
    lo, hi = benchmark.lower, benchmark.upper
    centre, half = (lo + hi) / 2.0, fraction * (hi - lo) / 2.0
    target = rng.uniform(centre - half, centre + half, n)
    return target - benchmark.optimum_x(n)


def shifted(benchmark: Benchmark, shift: Optional[np.ndarray]) -> ArrayFn:
    if shift is None:
        return benchmark.func
    shift = np.asarray(shift, dtype=float)
    return lambda x: benchmark.func(x - shift)
