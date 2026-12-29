"""VOA and VOA-GPU: the continuous Virus Optimization Algorithm on the CPU and, batched, on a GPU.

* :class:`VOA` (``voa.cpu``): the original algorithm, NumPy, one run at a time. The baseline.
* :class:`VOAGPU` (``voa.gpu``): the same algorithm, many runs at once on a PyTorch device.

Both share :class:`VOAConfig`, the benchmark definitions and :class:`RunResult`.
"""
import os

# The width of a batch changes at every replication, so tensors of many sizes come and go. With
# the default CUDA caching allocator this fragments memory until a large request fails although
# little memory is in use (seen on a 16 GB T4 at 1000D). Expandable segments avoid that. Set before
# the first CUDA allocation; a setting of the user is left untouched (the
# variable is PYTORCH_ALLOC_CONF from PyTorch 2.9, PYTORCH_CUDA_ALLOC_CONF before).
import torch as _torch

if not (os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")):
    _new_name = tuple(int(v) for v in _torch.__version__.split("+")[0].split(".")[:2]) >= (2, 9)
    os.environ["PYTORCH_ALLOC_CONF" if _new_name else "PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from .benchmarks import BENCHMARKS, FUNCTION_ORDER, Benchmark, get_benchmark, random_shift
from .config import VOAConfig
from .cpu import VOA, Problem
from .gpu import VOAGPU, BatchProblem, BatchResult, optimize
from .ipop import IPOPCMAES, IPOPConfig
from .ipop_gpu import IPOPGPU
from .result import RunResult

__all__ = ["IPOPCMAES", "IPOPConfig", "IPOPGPU", "BENCHMARKS", "FUNCTION_ORDER", "Benchmark", "get_benchmark", "random_shift", "VOAConfig",
           "VOA", "Problem", "VOAGPU", "BatchProblem", "BatchResult", "optimize", "RunResult"]
__version__ = "0.2.0"
