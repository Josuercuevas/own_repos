"""Self-adaptive Virus Optimization Algorithm (SaVOA) and the original VOA."""
from .benchmarks import BENCHMARKS, Benchmark, get_benchmark, random_shift
from .problem import BudgetExhausted, Problem
from .result import OptimizationResult
from .savoa import SaVOA, SaVOAConfig
from .voa import VOA, VOAConfig

__all__ = [
    "BENCHMARKS", "Benchmark", "get_benchmark", "random_shift", "Problem", "BudgetExhausted",
    "OptimizationResult", "SaVOA", "SaVOAConfig", "VOA", "VOAConfig", "optimize",
]
__version__ = "0.1.0"


def optimize(benchmark: str, dim: int, max_fes: int, seed: int, algorithm: str = "savoa",
             **config) -> OptimizationResult:
    """Convenience entry point: run one algorithm on one benchmark with a fixed seed."""
    import numpy as np

    algos = {"savoa": lambda: SaVOA(SaVOAConfig(**config)), "voa": lambda: VOA(VOAConfig(**config))}
    problem = Problem(get_benchmark(benchmark), dim, max_fes)
    return algos[algorithm]().run(problem, np.random.default_rng(seed))
