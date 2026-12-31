"""Instance suites and evaluation budgets of the benchmark protocol (docs/PROTOCOL.md).

TUNING instances are used only to design and tune the algorithms and are excluded from the
reported comparison. The TEST suite is every other vendored instance that satisfies the size
rules below; the rules are fixed in advance and applied mechanically. The ABLATION suite is a
fixed, size-stratified third of the test suite (every third test instance in order of size), on
which the component variants of DVOA are run. The HELD-OUT suite holds larger instances, outside
the size rules of the test suite, that are run once with the tuned parameters.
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
    # one instance of each 20-machine size class (the hardest Taillard classes)
    "pfsp": ["ta025", "ta055", "ta085"],
    # one instance per number of constraints, at the three sizes
    "mkp": ["mk5.100-15", "mk10.250-15", "mk30.500-15"],
}

HELDOUT: Dict[str, List[str]] = {
    # TSPLIB instances with 1000 < n <= 1432 that have a proven optimum (9 instances)
    "tsp": ["u1060", "vm1084", "pcb1173", "d1291", "rl1304", "rl1323", "nrw1379", "fl1400", "u1432"],
    # the 9 smallest set X instances above the test limit (400 < n <= 490)
    "cvrp": ["X-n411-k19", "X-n420-k130", "X-n429-k61", "X-n439-k37", "X-n449-k29", "X-n459-k26",
             "X-n469-k138", "X-n480-k70", "X-n491-k59"],
    # the QAPLIB instances with 100 < n <= 150
    "qap": ["esc128", "tai150b", "tho150"],
    "gap": [],  # the next larger GAP instances (n = 900) cost about 20 times a test run; none
    "top": [],  # every Chao instance of sets 4-7 with a reference value is already in the test suite
    "pfsp": [],  # ta111-ta120 (500 x 20): a run costs about 30 times a 200-job run; none
    "mkp": [],   # every Chu & Beasley instance is in the test or tuning suite
}

# evaluations (local-search calls) per run = FACTOR * size, at least MIN_EVALS
FACTOR = {"tsp": 20, "cvrp": 100, "qap": 100, "gap": 50, "top": 100, "pfsp": 20, "mkp": 10}
MIN_EVALS = 2000

MAX_SIZE = {"tsp": 1002, "cvrp": 400, "qap": 100, "gap": 400, "top": 1000, "pfsp": 200, "mkp": 500}
MIN_SIZE = {"tsp": 100, "cvrp": 1, "qap": 20, "gap": 1, "top": 1, "pfsp": 1, "mkp": 1}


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


def ablation_instances(kind: str) -> List[str]:
    """Every third test instance in order of (size, name), starting with the first."""
    ordered = sorted(test_instances(kind), key=lambda i: (size(kind, i), i))
    return ordered[::3]


def suite_instances(kind: str, suite: str) -> List[str]:
    """Instances of ``suite`` ("test", "ablation", "heldout" or "tuning") for one problem kind."""
    if suite == "test":
        return test_instances(kind)
    if suite == "ablation":
        return ablation_instances(kind)
    if suite == "heldout":
        return list(HELDOUT[kind])
    if suite == "tuning":
        return list(TUNING[kind])
    raise KeyError(f"unknown suite {suite!r}; expected test, ablation, heldout or tuning")
