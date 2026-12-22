"""Algorithms: DVOA and the baselines, built from a name and a parameter dictionary.

``make("dvoa", {"n_strong": 5})`` returns a DVOA with that setting and the other defaults.
Names ending in ``-nols`` run without local search. The ablation variants of DVOA are
``dvoa-noint`` (fixed kick strength, no intensity), ``dvoa-noav`` (no antivirus) and
``dvoa-nors`` (no stagnation restart).
"""
from __future__ import annotations

from typing import Dict, Optional

from .base import Budget, BudgetExhausted, Population, RunResult
from .baselines import ILS, MA, MLS, ILSConfig, MAConfig
from .voa import DVOA, DVOAConfig

ALGORITHMS = ("dvoa", "dvoa-noint", "dvoa-noav", "dvoa-nors", "ils", "ma", "mls",
              "dvoa-nols", "ils-nols", "ma-nols", "mls-nols")

__all__ = ["ALGORITHMS", "make", "DVOA", "DVOAConfig", "ILS", "ILSConfig", "MA", "MAConfig", "MLS",
           "Budget", "BudgetExhausted", "Population", "RunResult"]


def make(name: str, params: Optional[Dict] = None):
    params = dict(params or {})
    base, ls = (name[:-5], False) if name.endswith("-nols") else (name, True)
    if base == "dvoa":
        return DVOA(DVOAConfig(**params), ls, name)
    if base == "dvoa-noint":
        return DVOA(DVOAConfig(**{**params, "use_intensity": False}), ls, name)
    if base == "dvoa-noav":
        return DVOA(DVOAConfig(**{**params, "use_antivirus": False}), ls, name)
    if base == "dvoa-nors":
        return DVOA(DVOAConfig(**{**params, "use_restart": False}), ls, name)
    if base == "ils":
        return ILS(ILSConfig(**params), ls, name)
    if base == "ma":
        return MA(MAConfig(**params), ls, name)
    if base == "mls":
        if params:
            raise ValueError("mls has no parameters")
        return MLS(ls, name)
    raise KeyError(f"unknown algorithm {name!r}; expected one of {ALGORITHMS}")
