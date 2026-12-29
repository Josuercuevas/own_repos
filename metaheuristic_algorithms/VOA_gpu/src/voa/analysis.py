"""Statistical comparison of VOA-GPU with VOA (the original algorithm, ``voa.cpu``); writes REPORT.md.

For every result set, (dimension, shift, budget) and function:

* raw statistics of the absolute error |F(x) - F(x*)| (mean, SD, median, best, worst);
* the test statistic uses the CEC convention: errors below ``SOLVED`` = 1e-8 count as solved and
  are set to 1e-8. Below that level, differences reflect the floating-point format (float64 vs
  float32, flush-to-zero), not the algorithm;
* two-sided Mann-Whitney U against the VOA, Holm-corrected over all comparisons of the
  result set; Vargha-Delaney A12 with its magnitude (negligible < 0.06 <= small < 0.14 <= medium
  < 0.21 <= large, as |A12 - 0.5|);
* the verdict: '=' (no significant difference after Holm), 'better' or 'worse';
* the mean number of replications (iterations) of each implementation: a check on the population
  dynamics that does not depend on the error values;
* mean seconds per run and the speed-up over the VOA.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from .config import DISSERTATION_VOA, MAX_FES
from .experiments import IPOP_GPU_NAME, IPOP_NAME, VOA_NAME, load_runs

BASELINE = VOA_NAME  # the baseline result set


def reference_of(algo: str) -> Optional[str]:
    """The result set a set is compared with: a batched set (``<X>-GPU-<device>-<dtype>``) with its
    reference implementation ``<X>``. Reference implementations are not compared with each other:
    the study compares different algorithms only by speed."""
    if "-GPU" in algo:
        return algo.split("-GPU")[0]
    return None
ALPHA = 0.05
SOLVED = 1e-8


def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha-Delaney A: P(X > Y) + 0.5 P(X = Y). Below 0.5: X tends to be smaller (better)."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


def a12_magnitude(a: float) -> str:
    """Vargha–Delaney magnitude of A12: negligible (|A12−0.5| < 0.06), small (< 0.14), medium (< 0.21), large."""
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"


def mann_whitney(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Mann–Whitney U p-value; two constant samples give 1 if equal and 0 otherwise."""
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
    """Errors floored at the CEC solved threshold (1e-8): differences below it are not counted."""
    return np.maximum(e, SOLVED)


def fmt(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return "0" if x == 0 else f"{x:.2e}"


def load_all(out: Path) -> List[Dict]:
    """Every run record of every result set in ``out`` (``out/*/runs.jsonl``)."""
    runs: List[Dict] = []
    for f in sorted(out.glob("*/runs.jsonl")):
        runs += load_runs(f)
    return runs


def summarise(runs: List[Dict]) -> Dict[Tuple[int, bool, int, str], Dict[str, Dict]]:
    """Per-case statistics: ``{(dim, shifted, max_fes, function): {algorithm: stats}}``."""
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
        for algo, s in g.items():
            ref = g.get(reference_of(algo))
            if algo == BASELINE or ref is None:
                continue
            x, y = floored(s["errors"]), floored(ref["errors"])
            A = a12(x, y)
            rows.append({
                "algorithm": algo, "reference": reference_of(algo), "dim": dim, "shifted": shifted, "max_fes": max_fes, "function": fn,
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
    return DISSERTATION_VOA.get(dim, {}).get(fn, (None,))[0]


def write_report(out: Path) -> Path:
    """Write ``out/REPORT.md`` and ``out/summary.csv``: every result set against its reference
    (VOA-GPU-* and IPOP-CMA-ES against VOA, IPOP-CMA-ES-GPU-* against IPOP-CMA-ES), per case."""
    from .benchmarks import FUNCTION_ORDER

    runs = load_all(out)
    if not runs:
        raise SystemExit(f"no runs.jsonl found under {out}/*/")
    rows = compare(summarise(runs))
    order = {f: i for i, f in enumerate(FUNCTION_ORDER)}
    rows.sort(key=lambda r: (r["algorithm"], r["dim"], r["shifted"], r["max_fes"], order.get(r["function"], 99)))
    algos = sorted({r["algorithm"] for r in rows})

    L = ["# Batched implementations vs. their references", "",
         "Each result set is compared with its reference. **VOA-GPU** (result sets "
         "`VOA-GPU-<device>-<dtype>`, VOA batched on a PyTorch device) is compared with **VOA**, the "
         "original algorithm (NumPy, one run per CPU process; result set `VOA`). **IPOP-CMA-ES-GPU** "
         "(`IPOP-CMA-ES-GPU-<device>-<dtype>`) is compared with **IPOP-CMA-ES** (NumPy), and the batched "
         "**GA, PSO, DE, ABC** (`<X>-GPU-...`) with their NumPy references. Different algorithms are "
         "not compared with each other here: the study compares them only by speed (`speed/`).", "",
         "Error = |F(x) − F(x*)| of the best evaluated solution. Tests use the CEC convention (errors "
         f"< {SOLVED:g} count as solved and are set to {SOLVED:g}). Two-sided Mann–Whitney U, Holm-corrected "
         f"over all comparisons of a result set, α = {ALPHA}. A12 < 0.5 means smaller errors than the "
         "reference. '=' means no significant difference, which is the expected outcome for a batched "
         "implementation: the same algorithm, implemented differently.", "",
         "## Overview", "",
         "| Result set | Dim | Instances | Functions | = | better | worse | both always solved | "
         "iterations (set / reference) | speed-up of total time |", "|---|---|---|---|---|---|---|---|---|---|"]
    groups: Dict[Tuple, List[Dict]] = defaultdict(list)
    for r in rows:
        groups[(r["algorithm"], r["dim"], r["shifted"], r["max_fes"])].append(r)
    for (a, dim, sh, fes), rs in sorted(groups.items()):
        v = [r["verdict"] for r in rs]
        it = np.mean([r["iterations"] / r["ref_iterations"] for r in rs if r["ref_iterations"] > 0])
        t_gpu = sum(r["seconds_per_run"] * r["n"] for r in rs)
        t_voa = sum(r["ref_seconds_per_run"] * r["ref_n"] for r in rs)
        L.append(f"| {a} | {dim} | {'shifted' if sh else 'standard'}, {fes:,} FEs | {len(rs)} | {v.count('=')} | "
                 f"{v.count('better')} | {v.count('worse')} | {sum(r['both_solved'] for r in rs)} | "
                 f"{it:.3f} | ×{t_voa / t_gpu:.1f} |")
    L += ["", "Iterations (set / reference): mean over the functions of the ratio of the mean number of "
          "iterations per run (replications for VOA, generations for IPOP-CMA-ES); 1.000 means identical "
          "dynamics (meaningless for IPOP-CMA-ES against VOA, two different algorithms). Speed-up of total "
          "time: total seconds of the reference / total seconds of the result set (batched seconds per "
          "run = batch wall time / runs in the batch)."]

    for a in algos:
        current = None
        for r in [r for r in rows if r["algorithm"] == a]:
            grp = (r["dim"], r["shifted"], r["max_fes"])
            if grp != current:
                current = grp
                ref = r.get("reference", "VOA")
                L += ["", f"## {a} (reference: {ref}) — {r['dim']}D, {'shifted' if r['shifted'] else 'standard'}, "
                      f"{r['max_fes']:,} FEs", "",
                      f"| Function | Diss. VOA mean | {ref} mean (sd) | solved | {a} mean (sd) | solved | "
                      f"p (Holm) | A12 | verdict | iterations {ref} / set | speed-up |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            L.append(
                f"| {r['function']} | "
                f"{fmt(_dissertation(r['dim'], r['shifted'], r['max_fes'], r['function'])) if ref == 'VOA' else '–'} | "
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
