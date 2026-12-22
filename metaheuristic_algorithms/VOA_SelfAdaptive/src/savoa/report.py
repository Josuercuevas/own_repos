"""Summaries, statistical comparisons with the dissertation, and the Markdown report."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from .reference import FUNCTION_ORDER, REPORTED, REPORTED_SIGNIFICANT_30D, RUNS

SOLVED = 1e-8  # CEC convention: an error below 1e-8 counts as "found the optimum"
ALPHA = 0.05


def fmt(x: float) -> str:
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3e}"


def summarise(runs: List[Dict]) -> Dict[Tuple, Dict]:
    groups: Dict[Tuple, List[Dict]] = defaultdict(list)
    for r in runs:
        groups[(r["dim"], r["shifted"], r["max_fes"], r["function"], r["algorithm"])].append(r)
    out = {}
    for key, rs in groups.items():
        e = np.array([r["best_error"] for r in rs])
        out[key] = {
            "n": len(e), "mean": float(e.mean()), "sd": float(e.std(ddof=1)) if len(e) > 1 else 0.0,
            "median": float(np.median(e)), "min": float(e.min()), "max": float(e.max()),
            "solved_rate": float(np.mean(e < SOLVED)), "seconds": float(np.mean([r["seconds"] for r in rs])),
            "errors": e,
        }
    return out


def welch_from_stats(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int,
                     alternative: str = "two-sided") -> float:
    """Welch t-test p-value from summary statistics. With both SDs zero, returns 1 if the
    means are equal and 0 otherwise."""
    if s1 == 0 and s2 == 0:
        return 1.0 if m1 == m2 else 0.0
    res = stats.ttest_ind_from_stats(m1, s1, n1, m2, s2, n2, equal_var=False)
    t, p = float(res.statistic), float(res.pvalue)
    if alternative == "two-sided":
        return p
    one = p / 2.0
    if alternative == "greater":  # Ha: mean1 > mean2
        return one if t > 0 else 1.0 - one
    return one if t < 0 else 1.0 - one  # "less"


def magnitude_gap(a: float, b: float) -> float:
    """Orders of magnitude between two non-negative errors (errors below 1e-8 count as 1e-8)."""
    return abs(math.log10(max(a, SOLVED)) - math.log10(max(b, SOLVED)))


def ours(s: Optional[Dict]) -> str:
    if not s:
        return "—"
    return f"{fmt(s['mean'])} ± {fmt(s['sd'])} (median {fmt(s['median'])})"


def compare_to_reported(rep_mean: float, rep_sd: float, s: Dict) -> str:
    """Verdict for one table cell.

    * ``match``: both mean errors below 1e-8 (both found the optimum to CEC precision).
    * ``consistent``: Welch p >= 0.05 *and* the means are within one order of magnitude.
    * ``inconclusive``: p >= 0.05 only because of large variance; the means differ by more
      than an order of magnitude, so this is not evidence of agreement.
    * ``ours better`` / ``ours worse``: significant difference (p < 0.05).
    """
    if rep_mean < SOLVED and s["mean"] < SOLVED:
        return "match (both < 1e-8)"
    if rep_sd > rep_mean * math.sqrt(RUNS) * (1 + 1e-9):
        # For non-negative data the sample SD cannot exceed mean * sqrt(n).
        return "reported SD impossible (typo?)"
    p = welch_from_stats(rep_mean, rep_sd, RUNS, s["mean"], s["sd"], s["n"])
    gap = magnitude_gap(rep_mean, s["mean"])
    if p >= ALPHA:
        return f"consistent (p={p:.2f})" if gap <= 1.0 else f"inconclusive (p={p:.2f}, {gap:.0f} orders apart)"
    return f"{'ours better' if s['mean'] < rep_mean else 'ours worse'} (p={p:.1e})"


def audit_reported_tests() -> List[str]:
    """Recompute the one-sided t-tests of Table 5.4 from the dissertation's own Table 5.3."""
    lines = [
        "| Function | Reported Ha | Reported p | Recomputed p (Welch, from Table 5.3 mean/SD, n=30) |",
        "|---|---|---|---|",
    ]
    for f, ha in REPORTED_SIGNIFICANT_30D.items():
        vm, vs, sm, ss = REPORTED[30][f]
        alt = "greater" if ha == "VOA > SaVOA" else "less"
        p = welch_from_stats(vm, vs, RUNS, sm, ss, RUNS, alternative=alt)
        flag = "" if p < ALPHA else "  **not significant**"
        lines.append(f"| {f} | {ha} | 0.000 | {p:.3g}{flag} |")
    return lines


def _row_errors(summary: Dict, dim: int, shifted: bool, fes: int, f: str, alg: str) -> Optional[Dict]:
    return summary.get((dim, shifted, fes, f, alg))


def write_report(runs: List[Dict], out: Path) -> Path:
    summary = summarise(runs)
    with (out / "runs_compact.csv").open("w", newline="") as fh:  # small, committable per-run record
        w = csv.writer(fh)
        w.writerow(["algorithm", "function", "dim", "run", "max_fes", "shifted", "base_seed", "best_error",
                    "best_f", "fes", "iterations", "seconds"])
        for r in sorted(runs, key=lambda r: (r["dim"], r["shifted"], r["algorithm"], r["function"], r["run"])):
            w.writerow([r["algorithm"], r["function"], r["dim"], r["run"], r["max_fes"], int(r["shifted"]),
                        r["base_seed"], repr(r["best_error"]), repr(r["best_f"]), r["fes"], r["iterations"],
                        round(r["seconds"], 3)])
    with (out / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dim", "shifted", "max_fes", "function", "algorithm", "n", "mean", "sd", "median",
                    "min", "max", "solved_rate", "mean_seconds"])
        for k in sorted(summary, key=lambda k: (k[0], k[1], k[2], FUNCTION_ORDER.index(k[3]), k[4])):
            s = summary[k]
            w.writerow([*k, s["n"], s["mean"], s["sd"], s["median"], s["min"], s["max"], s["solved_rate"],
                        round(s["seconds"], 3)])

    configs = sorted({k[:3] for k in summary})
    algs = sorted({k[4] for k in summary})
    L: List[str] = ["# SaVOA replication report", "",
                    "Generated by `savoa-experiment report` from `runs.jsonl`. Errors are |F(x) - F(x*)| of the",
                    "best solution evaluated in each run; mean ± SD (and median) over the runs. Verdicts:",
                    "`match` both < 1e-8; `consistent` p >= 0.05 and means within 10x; `inconclusive` p >= 0.05",
                    "only because of variance; `ours better/worse` p < 0.05 (Welch t-test vs. the published mean/SD).", ""]

    for dim, shifted, fes in configs:
        tag = "optimum moved by a random location shift f(x - o)" if shifted else "functions as in the dissertation"
        L += [f"## {dim}D, {fes:.0e} FEs, {tag}", ""]
        ref = REPORTED.get(dim) if (not shifted and fes == {30: 1_000_000, 100: 2_000_000, 1000: 5_000_000}.get(dim)) else None
        head = ["Function"]
        if ref:
            head += ["Dissertation VOA", "This code VOA", "VOA verdict", "Dissertation SaVOA", "This code SaVOA",
                     "SaVOA verdict"]
            extra = [a for a in algs if a not in ("voa", "savoa")]
        else:
            extra = algs
        head += [f"This code {a}" for a in extra]
        L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for f in FUNCTION_ORDER:
            cells = [f]
            if ref:
                vm, vs, sm, ss = ref[f]
                for alg, (m, sd) in (("voa", (vm, vs)), ("savoa", (sm, ss))):
                    s = _row_errors(summary, dim, shifted, fes, f, alg)
                    cells.append(f"{fmt(m)} ± {fmt(sd)}")
                    cells.append(ours(s))
                    cells.append(compare_to_reported(m, sd, s) if s else "—")
            for alg in extra:
                s = _row_errors(summary, dim, shifted, fes, f, alg)
                cells.append(ours(s))
            if len(cells) > 1 and any(c != "—" for c in cells[1:]):
                L.append("| " + " | ".join(cells) + " |")
        L.append("")

    # Origin-bias section: same algorithm, same budget, plain vs shifted.
    pairs = [(d, fe) for d, sh, fe in configs if not sh and (d, True, fe) in configs]
    for dim, fes in pairs:
        L += [f"## Origin-bias check, {dim}D, {fes:.0e} FEs (median error: plain → shifted)", "",
              "| Function | " + " | ".join(algs) + " |", "|" + "---|" * (len(algs) + 1)]
        for f in FUNCTION_ORDER:
            cells = [f]
            for alg in algs:
                a = _row_errors(summary, dim, False, fes, f, alg)
                b = _row_errors(summary, dim, True, fes, f, alg)
                cells.append(f"{fmt(a['median'])} → {fmt(b['median'])}" if a and b else "—")
            L.append("| " + " | ".join(cells) + " |")
        L.append("")

    L += ["## Re-check of the dissertation's own significance claims (Table 5.4, 30D)", "",
          "Recomputed from the means and SDs printed in Table 5.3 (no new runs involved).", ""]
    L += audit_reported_tests()
    L.append("")
    path = out / "REPORT.md"
    path.write_text("\n".join(L))
    return path
