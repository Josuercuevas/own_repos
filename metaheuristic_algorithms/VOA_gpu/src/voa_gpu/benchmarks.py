"""The 16 continuous benchmarks of the dissertation, in PyTorch.

These are line-by-line ports of ``savoa.benchmarks`` (the CPU reference): same formulas, domains,
optimum locations and optimum values. ``tests/test_benchmarks.py`` checks every function against the
reference on random points, so the two implementations cannot drift apart silently.

Every function maps a tensor of shape ``(..., n)`` to shape ``(...)`` and runs on any device.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch

Fn = Callable[[torch.Tensor], torch.Tensor]

SCHWEFEL_226_X = 420.968746359982
SCHWEFEL_226_F = -418.982887272433799807913601398


def _ramp(x: torch.Tensor) -> torch.Tensor:
    """(i - 1) / (n - 1) for i = 1..n, on the device and dtype of x."""
    n = x.shape[-1]
    return torch.arange(n, device=x.device, dtype=x.dtype) / max(n - 1, 1)


def sphere(x: torch.Tensor) -> torch.Tensor:
    return (x * x).sum(-1)


def rosenbrock(x: torch.Tensor) -> torch.Tensor:
    a, b = x[..., :-1], x[..., 1:]
    return (100.0 * (b - a * a) ** 2 + (a - 1.0) ** 2).sum(-1)


def schwefel_2_26(x: torch.Tensor) -> torch.Tensor:
    return -(x * torch.sin(torch.sqrt(x.abs()))).sum(-1)


def schwefel_2_21(x: torch.Tensor) -> torch.Tensor:
    return x.abs().amax(-1)


def schwefel_1_2(x: torch.Tensor) -> torch.Tensor:
    return (torch.cumsum(x, -1) ** 2).sum(-1)


def schwefel_2_22(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs()
    prod = ax.prod(-1)
    # the running product can overflow to inf before it meets a zero (inf * 0 = NaN): the exact
    # product is then 0. Identical to the reference wherever the reference is defined.
    prod = torch.where((ax == 0).any(-1), torch.zeros_like(prod), prod)
    return ax.sum(-1) + prod


def ackley(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    t1 = -20.0 * torch.exp(-0.2 * torch.sqrt((x * x).sum(-1) / n))
    t2 = -torch.exp(torch.cos(2.0 * math.pi * x).sum(-1) / n)
    return t1 + t2 + 20.0 + math.e


def levy(x: torch.Tensor) -> torch.Tensor:
    w = 1.0 + (x - 1.0) / 4.0
    w1, wn, wi = w[..., 0], w[..., -1], w[..., :-1]
    body = ((wi - 1.0) ** 2 * (1.0 + 10.0 * torch.sin(math.pi * wi + 1.0) ** 2)).sum(-1)
    return torch.sin(math.pi * w1) ** 2 + body + (wn - 1.0) ** 2 * (1.0 + torch.sin(2.0 * math.pi * wn) ** 2)


def schaffer(x: torch.Tensor) -> torch.Tensor:
    y = torch.roll(x, -1, dims=-1)
    s = x * x + y * y
    return (0.5 + (torch.sin(torch.sqrt(s)) ** 2 - 0.5) / (1.0 + 0.001 * s) ** 2).sum(-1)


def griewank(x: torch.Tensor) -> torch.Tensor:
    i = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    return (x * x).sum(-1) / 4000.0 - torch.cos(x / torch.sqrt(i)).prod(-1) + 1.0


def rastrigin(x: torch.Tensor) -> torch.Tensor:
    return (x * x - 10.0 * torch.cos(2.0 * math.pi * x) + 10.0).sum(-1)


_W_A, _W_B, _W_KMAX = 0.5, 3.0, 20
_W_CONST = sum(_W_A ** k * math.cos(math.pi * _W_B ** k) for k in range(_W_KMAX + 1))


def weierstrass(x: torch.Tensor) -> torch.Tensor:
    """Accumulates over k instead of materialising the (..., n, k) tensor of the reference: same
    value, 21x less memory (that tensor would not fit on a GPU for large batches at 1000D)."""
    n = x.shape[-1]
    y = 2.0 * math.pi * (x + 0.5)
    acc = torch.zeros_like(x)
    for k in range(_W_KMAX + 1):
        acc += (_W_A ** k) * torch.cos((_W_B ** k) * y)
    return acc.sum(-1) - n * _W_CONST


def elliptic(x: torch.Tensor) -> torch.Tensor:
    c = torch.pow(torch.tensor(1e6, device=x.device, dtype=x.dtype), _ramp(x))
    return (c * x * x).sum(-1)


def different_powers(x: torch.Tensor) -> torch.Tensor:
    p = 2.0 + 4.0 * _ramp(x)
    return torch.sqrt((x.abs() ** p).sum(-1))


def drop_wave(x: torch.Tensor) -> torch.Tensor:
    s = (x * x).sum(-1)
    return -(1.0 + torch.cos(12.0 * torch.sqrt(s))) / (0.5 * s + 2.0)


def easom(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    sign = -((-1.0) ** n)
    return sign * torch.cos(x).prod(-1) * torch.exp(-((x - math.pi) ** 2).sum(-1))


@dataclass(frozen=True)
class Benchmark:
    key: str
    func: Fn
    lower: float
    upper: float
    optimum_location: float
    optimum_value_per_dim: float = 0.0
    optimum_value_const: float = 0.0
    shift_safe: bool = True
    # Weierstrass evaluates cos(2*pi*3^20*(x+0.5)): the argument reaches ~1e10, so float32 rounding
    # alone moves it by ~1e3 radians and the value is noise. It is always evaluated in float64.
    needs_float64: bool = False

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.func(x)

    def optimum_f(self, n: int) -> float:
        return self.optimum_value_const + self.optimum_value_per_dim * n


_BENCHMARKS: Tuple[Benchmark, ...] = (
    Benchmark("sphere", sphere, -100, 100, 0.0),
    Benchmark("rosenbrock", rosenbrock, -30, 30, 1.0),
    Benchmark("schwefel_2_26", schwefel_2_26, -500, 500, SCHWEFEL_226_X,
              optimum_value_per_dim=SCHWEFEL_226_F, shift_safe=False),
    Benchmark("schwefel_2_21", schwefel_2_21, -100, 100, 0.0),
    Benchmark("schwefel_1_2", schwefel_1_2, -10, 10, 0.0),
    Benchmark("schwefel_2_22", schwefel_2_22, -10, 10, 0.0),
    Benchmark("ackley", ackley, -32, 32, 0.0),
    Benchmark("levy", levy, -20, 10, 1.0),
    Benchmark("schaffer", schaffer, -100, 200, 0.0),
    Benchmark("griewank", griewank, -600, 600, 0.0),
    Benchmark("rastrigin", rastrigin, -5.12, 5.12, 0.0),
    Benchmark("weierstrass", weierstrass, -0.5, 0.5, 0.0, needs_float64=True),
    Benchmark("elliptic", elliptic, -100, 100, 0.0),
    Benchmark("different_powers", different_powers, -10, 10, 0.0),
    Benchmark("drop_wave", drop_wave, -100, 100, 0.0, optimum_value_const=-1.0),
    Benchmark("easom", easom, -100, 100, math.pi, optimum_value_const=-1.0),
)

BENCHMARKS: Dict[str, Benchmark] = {b.key: b for b in _BENCHMARKS}
FUNCTION_ORDER = tuple(b.key for b in _BENCHMARKS)


def get_benchmark(key: str) -> Benchmark:
    try:
        return BENCHMARKS[key]
    except KeyError:
        raise KeyError(f"unknown benchmark {key!r}; choose from {sorted(BENCHMARKS)}") from None


class BatchObjective:
    """Evaluates rows that belong to different independent runs, each with its own location shift.

    ``evaluate(rows, run_index)`` takes rows of shape (N, n) and the run each row belongs to (N,)
    and returns (N,) objective values in the working dtype. Large batches are split into chunks of
    at most ``chunk_elements`` scalars so that the temporaries of a benchmark fit in memory.
    """

    def __init__(self, benchmark: Benchmark, dim: int, device: torch.device, dtype: torch.dtype,
                 shifts: Optional[torch.Tensor] = None, chunk_elements: int = 1 << 26):
        if shifts is not None and not benchmark.shift_safe:
            raise ValueError(f"{benchmark.key} cannot be location-shifted")
        self.benchmark, self.dim, self.device, self.dtype = benchmark, dim, device, dtype
        self.eval_dtype = dtype
        if benchmark.needs_float64 and dtype != torch.float64:
            if device.type == "mps":
                raise ValueError(f"{benchmark.key} must be evaluated in float64, which "
                                 f"{device.type} does not support")
            self.eval_dtype = torch.float64
        self.shifts = None if shifts is None else shifts.to(device=device, dtype=self.eval_dtype)
        self.chunk_rows = max(1, chunk_elements // max(dim, 1))

    def evaluate(self, rows: torch.Tensor, run_index: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = torch.empty(rows.shape[0], device=rows.device, dtype=self.dtype)
        for a in range(0, rows.shape[0], self.chunk_rows):
            x = rows[a:a + self.chunk_rows].to(self.eval_dtype)
            if self.shifts is not None:
                x = x - self.shifts[run_index[a:a + self.chunk_rows]]
            out[a:a + self.chunk_rows] = self.benchmark.func(x).to(self.dtype)
        return out
