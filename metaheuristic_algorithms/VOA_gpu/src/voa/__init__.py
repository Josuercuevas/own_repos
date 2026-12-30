"""Batched (GPU) metaheuristics and the NumPy references they are verified against.

* :class:`VOA` (``voa.cpu``): the original continuous Virus Optimization Algorithm, NumPy, one run at
  a time. :class:`VOAGPU` (``voa.gpu``): the same algorithm, many runs at once on a PyTorch device.
* :class:`IPOPCMAES` (``voa.ipop``) and :class:`IPOPGPU` (``voa.ipop_gpu``): IPOP-CMA-ES, the second
  algorithm whose population changes size during a run.
* :class:`GA`, :class:`PSO`, :class:`DE`, :class:`ABC` (``voa.baselines``) and their batched versions
  :class:`GAGPU`, :class:`PSOGPU`, :class:`DEGPU`, :class:`ABCGPU` (``voa.baselines_gpu``): the
  fixed-population algorithms of the speed comparison.

All share the benchmark definitions (``voa.benchmarks``) and :class:`RunResult`. The experiments are
in ``voa.experiments``, the statistics in ``voa.analysis`` and the command line in ``voa.cli``.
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
from .baselines import ABC, DE, GA, PSO, ABCConfig, DEConfig, GAConfig, PSOConfig
from .baselines_gpu import ABCGPU, DEGPU, GAGPU, PSOGPU
from .result import RunResult

__all__ = ["GA", "PSO", "DE", "ABC", "GAConfig", "PSOConfig", "DEConfig", "ABCConfig",
           "GAGPU", "PSOGPU", "DEGPU", "ABCGPU", "IPOPCMAES", "IPOPConfig", "IPOPGPU", "BENCHMARKS", "FUNCTION_ORDER", "Benchmark", "get_benchmark", "random_shift", "VOAConfig",
           "VOA", "Problem", "VOAGPU", "BatchProblem", "BatchResult", "optimize", "RunResult"]
__version__ = "0.2.0"
