"""Comparison of the batched/GPU VOA with the original continuous VOA (the CPU reference).

For every (dimension, shift, budget, function) and every result set:

* solution quality: mean, SD and median of the absolute error over the runs;
* equivalence with the reference: two-sided Mann-Whitney U test and the Vargha-Delaney A12 effect
  size (A12 < 0.5: smaller errors than the reference). The GPU version is meant to be the *same*
  algorithm, so the expected outcome is "no significant difference";
* time: mean wall-clock seconds per run and the speed-up over the reference.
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

REFERENCE = "voa"  # algorithm name of the CPU reference records (savoa-experiment)
ALPHA = 0.05
SOLVED = 1e-8


def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha-Delaney A: P(X > Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


def mann_whitney(x: np.ndarray, y: np.ndarray) -> float:
    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        return 1.0
    return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def verdict(p: float, a: float) -> str:
    if math.isnan(p) or p >= ALPHA:
        return "="
    return "better" if a < 0.5 else "worse"


def fmt(x: Optional[float]) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3e}"


def load_all(out: Path) -> List[Dict]:
    runs: List[Dict] = []
    for f in sorted(out.glob("*/runs.jsonl")):
        runs += load_runs(f)
    return runs


def summarise(runs: List[Dict]) -> Dict[Tuple, Dict[str, Dict]]:
    groups: Dict[Tuple, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        groups[(r["dim"], bool(r["shifted"]), r["max_fes"], r["function"])][r["algorithm"]].append(r)
    out: Dict[Tuple, Dict[str, Dict]] = {}
    for key, algos in groups.items():
        out[key] = {}
        for name, rs in algos.items():
            e = np.array([r["best_error"] for r in rs], dtype=float)
            out[key][name] = {
                "n": len(e), "mean": float(e.mean()), "sd": float(e.std(ddof=1)) if len(e) > 1 else 0.0,
                "median": float(np.median(e)), "solved_rate": float(np.mean(e < SOLVED)),
                "seconds": float(np.mean([r["seconds"] for r in rs])),
                "iterations": float(np.mean([r["iterations"] for r in rs])), "errors": e,
            }
    return out


def write_report(out: Path) -> Path:
    from .benchmarks import FUNCTION_ORDER

    runs = load_all(out)
    if not runs:
        raise SystemExit(f"no runs.jsonl found under {out}/*/")
    summary = summarise(runs)
    try:
        from savoa.reference import REPORTED
    except ImportError:  # pragma: no cover
        REPORTED = {}
    algos = sorted({r["algorithm"] for r in runs} - {REFERENCE})
    order = {f: i for i, f in enumerate(FUNCTION_ORDER)}
    keys = sorted(summary, key=lambda k: (k[0], k[1], k[2], order.get(k[3], 99)))

    csv_rows, lines = [], ["# GPU-VOA vs. original VOA", ""]
    lines += [f"Result sets: reference = `{REFERENCE}` (original VOA, NumPy, CPU; not SaVOA); compared: "
              + ", ".join(f"`{a}`" for a in algos) + ".", "",
              f"Error = |F(x) − F(x*)| of the best evaluated solution. Test: two-sided Mann–Whitney U, "
              f"α = {ALPHA}; A12 < 0.5 means smaller errors than the reference. '=' means no significant "
              "difference, which is the expected outcome: the GPU version is the same algorithm.", ""]
    totals: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    current = None
    for key in keys:
        dim, shifted, max_fes, fn = key
        if (dim, shifted, max_fes) != current:
            current = (dim, shifted, max_fes)
            lines += ["", f"## {dim}D, {'shifted' if shifted else 'unshifted'}, {max_fes:,} FEs", "",
                      "| Function | Diss. VOA mean | Ref. mean (sd) | " +
                      " | ".join(f"{a} mean (sd) | p | A12 | vs. ref. | speed-up" for a in algos) + " |",
                      "|---|---|---|" + "---|---|---|---|---|" * len(algos)]
        g = summary[key]
        ref = g.get(REFERENCE)
        # the dissertation's numbers only apply to its own protocol (unshifted, its FE budget)
        protocol = not shifted and max_fes == MAX_FES.get(dim)
        diss = REPORTED.get(dim, {}).get(fn, (None,))[0] if protocol else None
        cells = [fn, fmt(diss), f"{fmt(ref['mean'])} ({fmt(ref['sd'])})" if ref else "–"]
        for a in algos:
            s = g.get(a)
            if s is None:
                cells += ["–"] * 5
                continue
            p = mann_whitney(s["errors"], ref["errors"]) if ref else float("nan")
            A = a12(s["errors"], ref["errors"]) if ref else float("nan")
            speed = ref["seconds"] / s["seconds"] if ref and s["seconds"] > 0 else float("nan")
            cells += [f"{fmt(s['mean'])} ({fmt(s['sd'])})", f"{p:.3f}", f"{A:.2f}", verdict(p, A),
                      f"×{speed:.1f}" if not math.isnan(speed) else "–"]
            if ref:
                t = totals[a]
                t["ref_seconds"] += ref["seconds"] * ref["n"]
                t["seconds"] += s["seconds"] * s["n"]
                t[verdict(p, A)] += 1
            csv_rows.append({
                "dim": dim, "shifted": shifted, "max_fes": max_fes, "function": fn, "algorithm": a,
                "n": s["n"], "mean": s["mean"], "sd": s["sd"], "median": s["median"],
                "solved_rate": s["solved_rate"], "seconds_per_run": s["seconds"], "iterations": s["iterations"],
                "ref_n": ref["n"] if ref else None, "ref_mean": ref["mean"] if ref else None,
                "ref_sd": ref["sd"] if ref else None, "ref_median": ref["median"] if ref else None,
                "ref_seconds_per_run": ref["seconds"] if ref else None, "ref_iterations": ref["iterations"] if ref else None,
                "dissertation_voa_mean": diss, "mannwhitney_p": p, "a12": A, "verdict": verdict(p, A),
                "speedup": speed,
            })
        lines.append("| " + " | ".join(cells) + " |")

    if totals:
        lines += ["", "## Totals", "", "| Result set | = | better | worse | reference CPU-seconds | "
                  "seconds | overall speed-up |", "|---|---|---|---|---|---|---|"]
        for a, t in totals.items():
            sp = t["ref_seconds"] / t["seconds"] if t["seconds"] else float("nan")
            lines.append(f"| {a} | {int(t['='])} | {int(t['better'])} | {int(t['worse'])} | "
                         f"{t['ref_seconds']:.0f} | {t['seconds']:.0f} | ×{sp:.1f} |")
        lines += ["", "Reference seconds are per run in one CPU process (runs in parallel worker "
                  "processes do not change this number). Batched seconds per run are the batch wall "
                  "time divided by the number of runs in the batch."]
    report = out / "REPORT.md"
    report.write_text("\n".join(lines) + "\n")
    if csv_rows:
        with (out / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    return report
