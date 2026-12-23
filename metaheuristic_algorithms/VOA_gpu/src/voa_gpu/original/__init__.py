"""VOA: the original continuous Virus Optimization Algorithm, NumPy implementation (CPU).

This is the baseline that VOA-GPU is compared against: one run at a time, float64, exactly as
published (Dissertation Chapter 3; Liang & Cuevas, Engineering Optimization 48(1), 2016). The
interpretation of every ambiguous point of the published description is documented in
docs/DESIGN.md, Sec. 2 and Appendix A.
"""
from .benchmarks import BENCHMARKS, Benchmark, get_benchmark, random_shift
from .problem import BudgetExhausted, Problem
from .result import OptimizationResult
from .voa import VOA, VOAConfig

__all__ = ["BENCHMARKS", "Benchmark", "get_benchmark", "random_shift", "Problem", "BudgetExhausted",
           "OptimizationResult", "VOA", "VOAConfig"]
