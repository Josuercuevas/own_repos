"""Replication of the dissertation's Chapter 6 DVOA (five encodings, Tables 6.1-6.5).

Kept as a record of the replication study; see results/RESULTS.md. The algorithm proposed for
publication is ``dvoa.algorithms.voa`` (see docs/ALGORITHM.md).
"""
from .encodings import DISSERTATION_METHODS, ENCODINGS, make_encoding
from .evaluator import BudgetExhausted, Evaluator
from .problems import make_problem
from .voa import DiscreteVOA, RunResult, VOAConfig, solve

__all__ = ["DISSERTATION_METHODS", "ENCODINGS", "make_encoding", "BudgetExhausted", "Evaluator",
           "make_problem", "DiscreteVOA", "RunResult", "VOAConfig", "solve"]
