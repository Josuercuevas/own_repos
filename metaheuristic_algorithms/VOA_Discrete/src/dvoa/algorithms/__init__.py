"""Algorithms: DVOA and the baselines, built from a name and a parameter dictionary.

``make("dvoa", {"n_strong": 5})`` returns a DVOA with that setting and the other defaults.
Names ending in ``-nols`` run without local search. The ablation variants of DVOA switch off one
component each: ``dvoa-nocoinf`` (co-infection), ``dvoa-noadapt`` (adaptive co-infection
probability), ``dvoa-noimmune`` (immune system: truncation survival and uniform partners),
``dvoa-noint`` (intensity), ``dvoa-nobasin`` (basin floor), ``dvoa-nodrift`` (plateau drift) and
``dvoa-nors`` (stagnation restart).
"""
from __future__ import annotations

from typing import Dict, Optional

from .base import Budget, BudgetExhausted, Population, RunResult
from .baselines import ILS, LAHC, MA, MLS, SA, ILSConfig, LAHCConfig, MAConfig, SAConfig
from .voa import DVOA, DVOAConfig

ABLATIONS = {
    "dvoa-nocoinf": {"use_coinfection": False},
    "dvoa-noadapt": {"use_adaptation": False},
    "dvoa-noimmune": {"use_immune": False},
    "dvoa-noint": {"use_intensity": False},
    "dvoa-nobasin": {"use_basin": False},
    "dvoa-nodrift": {"use_drift": False},
    "dvoa-nors": {"use_restart": False},
}
BASELINES = ("ils", "ma", "sa", "lahc", "mls")
ALGORITHMS = ("dvoa", *ABLATIONS, *BASELINES, *(f"{a}-nols" for a in ("dvoa", *BASELINES)))

__all__ = ["ABLATIONS", "ALGORITHMS", "BASELINES", "make", "DVOA", "DVOAConfig", "ILS", "ILSConfig", "MA",
           "MAConfig", "MLS", "SA", "SAConfig", "LAHC", "LAHCConfig",
           "Budget", "BudgetExhausted", "Population", "RunResult"]


def make(name: str, params: Optional[Dict] = None):
    params = dict(params or {})
    base, ls = (name[:-5], False) if name.endswith("-nols") else (name, True)
    if base == "dvoa":
        return DVOA(DVOAConfig(**params), ls, name)
    if base in ABLATIONS:
        return DVOA(DVOAConfig(**{**params, **ABLATIONS[base]}), ls, name)
    if base == "ils":
        return ILS(ILSConfig(**params), ls, name)
    if base == "ma":
        return MA(MAConfig(**params), ls, name)
    if base == "sa":
        return SA(SAConfig(**params), ls, name)
    if base == "lahc":
        return LAHC(LAHCConfig(**params), ls, name)
    if base == "mls":
        if params:
            raise ValueError("mls has no parameters")
        return MLS(ls, name)
    raise KeyError(f"unknown algorithm {name!r}; expected one of {ALGORITHMS}")
