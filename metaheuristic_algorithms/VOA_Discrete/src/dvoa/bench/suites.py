"""Instance suites and evaluation budgets of the benchmark protocol (docs/PROTOCOL.md).

TUNING instances are used only to choose parameters (``bench.tune``) and are excluded from the
reported comparison. The TEST suite is every other vendored instance that satisfies the size
rules below; the rules are fixed in advance and applied mechanically.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List

from ..problems import KINDS, available, load, reference

TUNING: Dict[str, List[str]] = {
    "tsp": ["kroB150", "kroB200", "pr264", "rd400"],
    # set X instances at the 1st, 2nd and 3rd size quartiles of those with n <= 400
    "cvrp": ["X-n167-k10", "X-n237-k14", "X-n308-k13"],
    "qap": ["nug28", "tai40a", "sko49", "ste36b"],
    "gap": ["c520-1", "b10200", "d10200", "e10200"],
    "top": ["p4.3.k", "p5.3.r", "p7.2.p"],
}

# evaluations (local-search calls) per run = FACTOR * size, at least MIN_EVALS
FACTOR = {"tsp": 20, "cvrp": 100, "qap": 100, "gap": 50, "top": 100}
MIN_EVALS = 2000

MAX_SIZE = {"tsp": 1002, "cvrp": 400, "qap": 100, "gap": 400, "top": 1000}
MIN_SIZE = {"tsp": 100, "cvrp": 1, "qap": 20, "gap": 1, "top": 1}


@lru_cache(maxsize=None)
def size(kind: str, instance: str) -> int:
    return load(kind, instance).size


def budget(kind: str, instance: str) -> int:
    return max(MIN_EVALS, FACTOR[kind] * size(kind, instance))


def _top_set(name: str) -> int:
    m = re.match(r"p(\d)\.", name)
    return int(m.group(1)) if m else 0


@lru_cache(maxsize=None)
def test_instances(kind: str) -> List[str]:
    if kind not in KINDS:
        raise KeyError(kind)
    out = []
    for inst in available(kind):
        if inst in TUNING[kind]:
            continue
        if kind == "top" and _top_set(inst) not in (4, 5, 6, 7):
            continue  # sets 1-3 are small (n <= 33) and solved by every method
        ref = reference(kind, inst)
        if ref.value is None:
            continue  # no published reference value (mostly trivial TOP cases left out of the literature)
        if ref.status == "fixed_fleet":
            continue  # CVRP Augerat sets: optima for a fixed fleet, not comparable with the model
        if MIN_SIZE[kind] <= size(kind, inst) <= MAX_SIZE[kind]:
            out.append(inst)
    return out
