"""Comparison of the batched/GPU VOA with the original continuous VOA.

The baseline (algorithm name ``voa``, folder ``reference/``) is the ORIGINAL VOA: class ``VOA`` in
``VOA_SelfAdaptive/src/savoa/voa.py``, NumPy, one run per process. It is not SaVOA.

For every result set, (dimension, shift, budget) and function:

* raw statistics of the absolute error |F(x) - F(x*)| (mean, SD, median, best, worst);
* the test statistic uses the CEC convention: errors below ``SOLVED`` = 1e-8 count as solved and
  are set to 1e-8. Below that level, differences reflect the floating-point format (float64 vs
  float32, flush-to-zero), not the algorithm;
* two-sided Mann-Whitney U against the original VOA, Holm-corrected over all comparisons of the
  result set; Vargha-Delaney A12 with its magnitude (negligible < 0.06 <= small < 0.14 <= medium
  < 0.21 <= large, as |A12 - 0.5|);
* the verdict: '=' (no significant difference after Holm), 'better' or 'worse';
* the mean number of replications (iterations) of each implementation: a check on the population
  dynamics that does not depend on the error values;
* mean seconds per run and the speed-up over the original VOA.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from .experiments import MAX_FES, load_runs

REFERENCE = "voa"  # algorithm name of the original-VOA records (written by savoa-experiment --algorithms voa)
REFERENCE_NAME = "original VOA"
ALPHA = 0.05
SOLVED = 1e-8


def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha-Delaney A: P(X > Y) + 0.5 P(X = Y). Below 0.5: X tends to be smaller (better)."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


def a12_magnitude(a: float) -> str:
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"


def mann_whitney(x: np.ndarray, y: np.ndarray) -> float:
    if np.all(x == x[0]) and np.all(y == y[0]):
        return 1.0 if x[0] == y[0] else 0.0
    return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def holm(pvalues: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj.tolist()


def floored(e: np.ndarray) -> np.ndarray:
    return np.maximum(e, SOLVED)


def fmt(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return "0" if x == 0 else f"{x:.2e}"


def load_all(out: Path) -> List[Dict]:
    runs: List[Dict] = []
    for f in sorted(out.glob("*/runs.jsonl")):
        runs += load_runs(f)
    return runs


def summarise(runs: List[Dict]) -> Dict[Tuple[int, bool, int, str], Dict[str, Dict]]:
    groups: Dict[Tuple, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        groups[(r["dim"], bool(r["shifted"]), r["max_fes"], r["function"])][r["algorithm"]].append(r)
    out: Dict[Tuple, Dict[str, Dict]] = {}
    for key, algos in groups.items():
        out[key] = {}
        for name, rs in algos.items():
            rs = sorted(rs, key=lambda r: r["run"])
            e = np.array([r["best_error"] for r in rs], dtype=float)
            out[key][name] = {
                "n": len(e), "mean": float(e.mean()), "sd": float(e.std(ddof=1)) if len(e) > 1 else 0.0,
                "median": float(np.median(e)), "min": float(e.min()), "max": float(e.max()),
                "solved_rate": float(np.mean(e < SOLVED)),
                "seconds": float(np.mean([r["seconds"] for r in rs])),
                "iterations": float(np.mean([r["iterations"] for r in rs])), "errors": e,
            }
    return out


def compare(summary) -> List[Dict]:
    """One row per (result set, group, function) with tests; Holm within each result set."""
    rows: List[Dict] = []
    for (dim, shifted, max_fes, fn), g in summary.items():
        ref = g.get(REFERENCE)
        if ref is None:
            continue
        for algo, s in g.items():
            if algo == REFERENCE:
                continue
            x, y = floored(s["errors"]), floored(ref["errors"])
            A = a12(x, y)
            rows.append({
                "algorithm": algo, "dim": dim, "shifted": shifted, "max_fes": max_fes, "function": fn,
                "n": s["n"], "mean": s["mean"], "sd": s["sd"], "median": s["median"], "min": s["min"],
                "max": s["max"], "solved_rate": s["solved_rate"], "iterations": s["iterations"],
                "seconds_per_run": s["seconds"],
                "ref_n": ref["n"], "ref_mean": ref["mean"], "ref_sd": ref["sd"], "ref_median": ref["median"],
                "ref_min": ref["min"], "ref_max": ref["max"], "ref_solved_rate": ref["solved_rate"],
                "ref_iterations": ref["iterations"], "ref_seconds_per_run": ref["seconds"],
                "p": mann_whitney(x, y), "a12": A, "a12_magnitude": a12_magnitude(A),
                "both_solved": bool(np.all(x == SOLVED) and np.all(y == SOLVED)),
                "speedup": ref["seconds"] / s["seconds"] if s["seconds"] > 0 else float("nan"),
            })
    by_algo: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        by_algo[r["algorithm"]].append(r)
    for rs in by_algo.values():
        for r, p in zip(rs, holm([r["p"] for r in rs])):
            r["p_holm"] = p
            r["verdict"] = "=" if p >= ALPHA else ("better" if r["a12"] < 0.5 else "worse")
    return rows


def _dissertation(dim: int, shifted: bool, max_fes: int, fn: str) -> Optional[float]:
    if shifted or max_fes != MAX_FES.get(dim):
        return None  # the dissertation's numbers only apply to its own protocol
    try:
        from savoa.reference import REPORTED
    except ImportError:  # pragma: no cover
        return None
    return REPORTED.get(dim, {}).get(fn, (None,))[0]


def write_report(out: Path) -> Path:
    from .benchmarks import FUNCTION_ORDER

    runs = load_all(out)
    if not runs:
        raise SystemExit(f"no runs.jsonl found under {out}/*/")
    rows = compare(summarise(runs))
    order = {f: i for i, f in enumerate(FUNCTION_ORDER)}
    rows.sort(key=lambda r: (r["algorithm"], r["dim"], r["shifted"], r["max_fes"], order.get(r["function"], 99)))
    algos = sorted({r["algorithm"] for r in rows})

    L = ["# Batched/GPU VOA vs. the original VOA", "",
         f"Baseline: **{REFERENCE_NAME}** (result set `{REFERENCE}`, folder `reference/`): class `VOA` of "
         "`VOA_SelfAdaptive/src/savoa/voa.py`, NumPy, one run per CPU process. **Not SaVOA.**", "",
         "Error = |F(x) − F(x*)| of the best evaluated solution. Tests use the CEC convention (errors "
         f"< {SOLVED:g} count as solved and are set to {SOLVED:g}). Two-sided Mann–Whitney U, Holm-corrected "
         f"over all comparisons of a result set, α = {ALPHA}. A12 < 0.5 means smaller errors than the "
         "original VOA. '=' means no significant difference, which is the expected outcome: the same "
         "algorithm, implemented differently.", "",
         "## Overview", "",
         "| Result set | Dim | Instances | Functions | = | better | worse | both always solved | "
         "replications (ours / original) | speed-up of total time |", "|---|---|---|---|---|---|---|---|---|---|"]
    groups: Dict[Tuple, List[Dict]] = defaultdict(list)
    for r in rows:
        groups[(r["algorithm"], r["dim"], r["shifted"], r["max_fes"])].append(r)
    for (a, dim, sh, fes), rs in sorted(groups.items()):
        v = [r["verdict"] for r in rs]
        it = np.mean([r["iterations"] / r["ref_iterations"] for r in rs if r["ref_iterations"] > 0])
        t_ours = sum(r["seconds_per_run"] * r["n"] for r in rs)
        t_ref = sum(r["ref_seconds_per_run"] * r["ref_n"] for r in rs)
        L.append(f"| {a} | {dim} | {'shifted' if sh else 'standard'}, {fes:,} FEs | {len(rs)} | {v.count('=')} | "
                 f"{v.count('better')} | {v.count('worse')} | {sum(r['both_solved'] for r in rs)} | "
                 f"{it:.3f} | ×{t_ref / t_ours:.1f} |")
    L += ["", "Replications (ours / original): mean over the functions of the ratio of the mean number of "
          "replications per run; 1.000 means identical population dynamics. Speed-up of total time: total "
          "seconds of the original VOA / total seconds of the result set (batched seconds per run = batch "
          "wall time / runs in the batch)."]

    for a in algos:
        current = None
        for r in [r for r in rows if r["algorithm"] == a]:
            grp = (r["dim"], r["shifted"], r["max_fes"])
            if grp != current:
                current = grp
                L += ["", f"## {a} — {r['dim']}D, {'shifted' if r['shifted'] else 'standard'}, "
                      f"{r['max_fes']:,} FEs", "",
                      "| Function | Diss. VOA mean | Original VOA mean (sd) | solved | Ours mean (sd) | solved | "
                      "p (Holm) | A12 | verdict | replications orig. / ours | speed-up |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            L.append(
                f"| {r['function']} | {fmt(_dissertation(r['dim'], r['shifted'], r['max_fes'], r['function']))} | "
                f"{fmt(r['ref_mean'])} ({fmt(r['ref_sd'])}) | {r['ref_solved_rate']:.0%} | "
                f"{fmt(r['mean'])} ({fmt(r['sd'])}) | {r['solved_rate']:.0%} | {r['p_holm']:.3f} | "
                f"{r['a12']:.2f} {r['a12_magnitude']} | {r['verdict']} | "
                f"{r['ref_iterations']:.0f} / {r['iterations']:.0f} | ×{r['speedup']:.1f} |")

    failures = sorted(out.glob("*/failures.jsonl"))
    if failures:
        L += ["", "## Failed batches", ""]
        for f in failures:
            for rec in load_runs(f):
                L.append(f"* {f.parent.name}: {rec['function']} {rec['dim']}D runs {rec['runs']}: {rec['error']}")
    report = out / "REPORT.md"
    report.write_text("\n".join(L) + "\n")
    if rows:
        with (out / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return report
