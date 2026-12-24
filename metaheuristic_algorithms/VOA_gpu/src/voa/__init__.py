"""VOA and VOA-GPU: the continuous Virus Optimization Algorithm on the CPU and, batched, on a GPU.

* :class:`VOA` (``voa.cpu``): the original algorithm, NumPy, one run at a time. The baseline.
* :class:`VOAGPU` (``voa.gpu``): the same algorithm, many runs at once on a PyTorch device.

Both share :class:`VOAConfig`, the benchmark definitions and :class:`RunResult`.
"""
from .benchmarks import BENCHMARKS, FUNCTION_ORDER, Benchmark, get_benchmark, random_shift
from .config import VOAConfig
from .cpu import VOA, Problem
from .gpu import VOAGPU, BatchProblem, BatchResult, optimize
from .result import RunResult

__all__ = ["BENCHMARKS", "FUNCTION_ORDER", "Benchmark", "get_benchmark", "random_shift", "VOAConfig",
           "VOA", "Problem", "VOAGPU", "BatchProblem", "BatchResult", "optimize", "RunResult"]
__version__ = "0.2.0"
