"""GPU (CUDA) accelerated, batched Virus Optimization Algorithm."""
from .benchmarks import BENCHMARKS, FUNCTION_ORDER, Benchmark, get_benchmark
from .device import resolve_device, resolve_dtype
from .voa import BatchedVOA, BatchProblem, BatchResult, RunResult, VOAConfig, optimize

__all__ = [
    "BENCHMARKS", "FUNCTION_ORDER", "Benchmark", "get_benchmark", "resolve_device", "resolve_dtype",
    "BatchedVOA", "BatchProblem", "BatchResult", "RunResult", "VOAConfig", "optimize",
]
__version__ = "0.1.0"
