"""Algorithms: DVOA and the baselines, built from a name and a parameter dictionary.

``make("dvoa", {"n_strong": 5})`` returns a DVOA with that setting and the other defaults.
Names ending in ``-nols`` run without local search. The ablation variants of DVOA are
``dvoa-noint`` (no intensity: fixed strong change), ``dvoa-noav`` (no antivirus), ``dvoa-nors``
(no stagnation restart), ``dvoa-nobasin`` (no basin floor), ``dvoa-nodrift`` (ties keep the older
virus), ``dvoa-norecomb`` (no co-infection), ``dvoa-noimmune`` (antivirus without immune
recognition: worst first) and ``dvoa-v1`` (the first version: none of these additions).
"""
from __future__ import annotations

from typing import Dict, Optional

from .base import Budget, BudgetExhausted, Population, RunResult
from .baselines import ILS, MA, MLS, ILSConfig, MAConfig
from .voa import DVOA, DVOAConfig

ABLATIONS = {
    "dvoa-noint": {"use_intensity": False},
    "dvoa-noav": {"use_antivirus": False},
    "dvoa-nors": {"use_restart": False},
    "dvoa-nobasin": {"kick_floor": "none"},
    "dvoa-nodrift": {"ties": "older"},
    "dvoa-v1": {"kick_floor": "none", "ties": "older", "p_recomb": 0.0, "antivirus_mode": "voa"},
    "dvoa-norecomb": {"p_recomb": 0.0},
    "dvoa-noimmune": {"antivirus_mode": "voa"},
}
ALGORITHMS = ("dvoa", *ABLATIONS, "ils", "ma", "mls", "dvoa-nols", "ils-nols", "ma-nols", "mls-nols")

__all__ = ["ABLATIONS", "ALGORITHMS", "make", "DVOA", "DVOAConfig", "ILS", "ILSConfig", "MA", "MAConfig", "MLS",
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
    if base == "mls":
        if params:
            raise ValueError("mls has no parameters")
        return MLS(ls, name)
    raise KeyError(f"unknown algorithm {name!r}; expected one of {ALGORITHMS}")
