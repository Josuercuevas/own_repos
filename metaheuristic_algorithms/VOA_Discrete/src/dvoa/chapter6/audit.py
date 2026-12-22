"""Consistency checks of the published Tables 6.1-6.5 (no runs involved).

Each finding has a severity:

* ``impossible``: cannot happen for any instance (e.g. an average outside [min, max]).
* ``impossible-if-standard``: cannot happen on the standard library instances of that problem
  (e.g. a non-integer single-run value for a QAPLIB instance, whose costs are all integers).
* ``impossible-if-candidate``: cannot happen if the column is the candidate instance in
  :data:`dvoa.reference.CANDIDATES` (e.g. a GAP value above the instance's maximum).
* ``check``: worth checking, but explainable (e.g. a TSP value slightly below the optimum
  computed with rounded distances when the table seems to use real-valued distances).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..instances import INSTANCES
from .reference import CANDIDATES, METHODS, PROBLEMS, REPORTED, TABLE

INTEGER_VALUED = {"qap": "QAPLIB costs", "gap": "OR-Library GAP profits", "top": "TOP scores"}


@dataclass(frozen=True)
class Finding:
    severity: str
    table: str
    method: str
    problem: str
    instance: int  # 1-based, as in the dissertation
    message: str


def audit_reported() -> List[Finding]:
    out: List[Finding] = []
    for method in METHODS:
        for problem in PROBLEMS:
            for i, (avg, mx, mn) in enumerate(REPORTED[method][problem]):
                where = dict(table=TABLE[method], method=method, problem=problem, instance=i + 1)
                if mx < mn:
                    out.append(Finding("impossible", message=f"max {mx} < min {mn}", **where))
                if not mn <= avg <= mx:
                    out.append(Finding("impossible", message=f"average {avg} outside [min {mn}, max {mx}]", **where))
                if problem in INTEGER_VALUED:
                    bad = [v for v in (mx, mn) if abs(v - round(v)) > 1e-9]
                    if bad:
                        out.append(Finding(
                            "impossible-if-standard",
                            message=f"single-run value(s) {bad} not integer; {INTEGER_VALUED[problem]} are integers",
                            **where))
                key = CANDIDATES[problem][i][0]
                if key is None:
                    continue
                info = INSTANCES[key]
                if not info.proven_optimal or info.best_known is None:
                    continue
                opt = info.best_known
                if problem == "gap":  # maximisation: nothing feasible exceeds the optimum
                    above = [v for v in (avg, mx, mn) if v > opt + 1e-9]
                    if above:
                        out.append(Finding("impossible-if-candidate",
                                           message=f"value(s) {above} above the maximum {opt:g} of {key}", **where))
                elif problem == "qap":
                    if mn < opt - 1e-9:
                        out.append(Finding("impossible-if-candidate",
                                           message=f"min {mn} below the optimum {opt:g} of {key}", **where))
                elif problem in ("tsp", "cvrp"):
                    if mn < opt - 1e-9:
                        out.append(Finding("check", message=(
                            f"min {mn} below the optimum {opt:g} of {key} (optimum defined with rounded "
                            f"distances; the table appears to use real-valued distances)"), **where))
    return out


def audit_markdown() -> List[str]:
    rows = audit_reported()
    lines = ["| Severity | Table | Method | Problem | Instance | Finding |", "|---|---|---|---|---|---|"]
    order = {"impossible": 0, "impossible-if-standard": 1, "impossible-if-candidate": 2, "check": 3}
    for f in sorted(rows, key=lambda f: (order[f.severity], f.table, f.problem, f.instance)):
        lines.append(f"| {f.severity} | {f.table} | {f.method} | {f.problem.upper()} | {f.instance} | {f.message} |")
    return lines
