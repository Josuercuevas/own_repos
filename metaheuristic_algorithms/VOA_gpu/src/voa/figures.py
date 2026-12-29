"""Figures for the paper (PDF for the manuscript, PNG for quick viewing).

* ``convergence_<dim>D[_shifted].pdf``: median best error vs. FEs with the interquartile band,
  one panel per function, VOA and every VOA-GPU result set;
* ``errors_<dim>D[_shifted].pdf``: final-error distribution of every function (box plots);
* ``speedup.pdf``: speed-up over VOA vs. concurrent runs, one line per dimension
  (from ``scaling/scaling.csv``).

Needs matplotlib (``pip install -e ".[plots]"``).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from .benchmarks import FUNCTION_ORDER, get_benchmark
from .experiments import load_runs
from .analysis import BASELINE, SOLVED, load_all

# Default categorical slots, in fixed order (validated palette), with a line style each so that
# identity never depends on colour alone (grayscale print, colour-vision deficiency).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
STYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1))]
PRIORITY = [BASELINE, "VOA-GPU-cuda-float64", "VOA-GPU-cuda-float32", "VOA-GPU-cpu-float64",
            "VOA-GPU-cpu-float32", "VOA-GPU-mps-float32"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIM_RAMP = {30: "#84b9f3", 100: "#257de0", 1000: "#0e3d7e"}  # ordinal blue ramp
CONVERGENCE_FLOOR = 1e-20


def label(algo: str) -> str:
    """Legend name of a result set: ``VOA`` or ``VOA-GPU (<device>, <dtype>)``."""
    if algo == BASELINE:
        return "VOA (NumPy, CPU)"
    parts = algo.split("-")
    if len(parts) == 4 and algo.startswith("VOA-GPU-"):
        dev = {"cuda": "CUDA", "cpu": "on CPU", "mps": "Apple MPS"}.get(parts[2], parts[2])
        return f"VOA-GPU ({dev}, {parts[3]})"
    return algo


def _style(plt) -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 8, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def _assign(algos) -> Dict[str, int]:
    ordered = [a for a in PRIORITY if a in algos] + sorted(a for a in algos if a not in PRIORITY)
    return {a: i for i, a in enumerate(ordered[: len(SLOTS)])}


def _save(fig, out: Path, name: str) -> List[Path]:
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=200)
        paths.append(p)
    return paths


def _grid(n: int):
    cols = 4
    return (n + cols - 1) // cols, cols


def write_figures(out: Path) -> List[Path]:
    """Write the convergence, error and speed figures of ``out`` to ``out/figures`` (PDF and PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    runs = load_all(out)
    slot = _assign({r["algorithm"] for r in runs})
    groups: Dict[tuple, Dict[str, Dict[str, List[Dict]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in runs:
        if r["algorithm"] in slot:
            groups[(r["dim"], bool(r["shifted"]), r["max_fes"])][r["function"]][r["algorithm"]].append(r)
    written: List[Path] = []
    for (dim, shifted, fes), by_fn in sorted(groups.items()):
        fns = [f for f in FUNCTION_ORDER if f in by_fn]
        tag = f"{dim}D" + ("_shifted" if shifted else "")
        title = f"{dim}D, {'shifted' if shifted else 'standard'} instances, {fes:,} FEs"
        rows, cols = _grid(len(fns))

        # ---- convergence ----------------------------------------------------------------------
        fig, axes = plt.subplots(rows, cols, figsize=(7.2, 1.75 * rows), squeeze=False)
        for ax, fn in zip(axes.flat, fns):
            top = 0.0
            for algo, rs in sorted(by_fn[fn].items(), key=lambda kv: slot[kv[0]]):
                k = min(len(r["trace"]) for r in rs)
                if k == 0:
                    continue
                t = np.array([[p for p in r["trace"][:k]] for r in rs], dtype=float)  # (runs, k, 2)
                x = np.median(t[:, :, 0], axis=0)
                e = np.clip(t[:, :, 1], CONVERGENCE_FLOOR, None)
                with np.errstate(invalid="ignore"):  # +inf errors (Schwefel 2.22 overflow, DESIGN.md 7.1)
                    q1, med, q3 = np.percentile(e, [25, 50, 75], axis=0)
                if not np.isfinite(med).all():  # leave the infinite stretch out: lines start once finite
                    q1, med, q3 = (np.where(np.isfinite(v), v, np.nan) for v in (q1, med, q3))
                    if algo == min(by_fn[fn], key=slot.get):  # once per panel
                        ax.annotate("starts at +inf\n(overflow)", (0.97, 0.95), xycoords="axes fraction",
                                    ha="right", va="top", fontsize=6, color=TEXT2)
                i = slot[algo]
                ax.fill_between(x, q1, q3, color=SLOTS[i], alpha=0.15, linewidth=0)
                ax.plot(x, med, color=SLOTS[i], linestyle=STYLES[i], linewidth=1.5, label=label(algo))
                top = max(top, np.nanmax(q3))
            ax.set_xscale("log")
            ax.set_yscale("log")
            if top > 1e100:  # near the float64 limit the log autoscale (and its tick locator above ~1e200) overflows
                ax.set_ylim(CONVERGENCE_FLOOR / 10, 10.0 ** min(200, np.ceil(np.log10(top)) + 10))
            ax.set_title(get_benchmark(fn).title)
        for ax in list(axes.flat)[len(fns):]:
            ax.set_visible(False)
        fig.supxlabel("function evaluations", fontsize=8, color=TEXT2)
        fig.supylabel(f"best error |F(x) − F(x*)| (median, IQR; clipped at {CONVERGENCE_FLOOR:g})",
                      fontsize=8, color=TEXT2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels))
        fig.suptitle(f"Convergence — {title}", y=1.05, va="bottom", fontsize=9, color=TEXT)
        fig.tight_layout()
        written += _save(fig, figdir, f"convergence_{tag}")
        plt.close(fig)

        # ---- final error distributions -----------------------------------------------------------
        fig, axes = plt.subplots(rows, cols, figsize=(7.2, 1.6 * rows), squeeze=False)
        for ax, fn in zip(axes.flat, fns):
            algos = sorted(by_fn[fn], key=lambda a: slot[a])
            data = [np.maximum([r["best_error"] for r in by_fn[fn][a]], SOLVED) for a in algos]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                            medianprops={"color": TEXT, "linewidth": 1.2},
                            flierprops={"marker": "o", "markersize": 2.5, "markeredgewidth": 0.5},
                            whiskerprops={"color": AXIS}, capprops={"color": AXIS})
            for patch, a in zip(bp["boxes"], algos):
                patch.set_facecolor(SLOTS[slot[a]])
                patch.set_edgecolor("white")
                patch.set_linewidth(1.0)
                patch.set_alpha(0.85)
            for fl, a in zip(bp["fliers"], algos):
                fl.set_markeredgecolor(SLOTS[slot[a]])
            ax.set_yscale("log")
            ax.set_xticks([])
            ax.set_title(get_benchmark(fn).title)
        for ax in list(axes.flat)[len(fns):]:
            ax.set_visible(False)
        from matplotlib.patches import Patch
        all_algos = sorted({a for fn in fns for a in by_fn[fn]}, key=lambda a: slot[a])
        fig.legend([Patch(facecolor=SLOTS[slot[a]]) for a in all_algos], [label(a) for a in all_algos],
                   loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(all_algos))
        fig.supylabel(f"final error (30 runs; below {SOLVED:g} = solved, drawn at {SOLVED:g})",
                      fontsize=8, color=TEXT2)
        fig.suptitle(f"Final error — {title}", y=1.05, va="bottom", fontsize=9, color=TEXT)
        fig.tight_layout()
        written += _save(fig, figdir, f"errors_{tag}")
        plt.close(fig)

    # rows marked out_of_memory record where a series stopped; they carry no timing
    scaling = [r for r in load_runs(out / "scaling" / "scaling.jsonl") if not r.get("out_of_memory")]
    if scaling:
        written += _speedup_figure(plt, scaling, figdir)
    return written


def _speedup_figure(plt, rows: List[Dict], figdir: Path) -> List[Path]:
    panels = sorted({(r["device_name"], r["dtype"]) for r in rows})
    fns = sorted({r["function"] for r in rows})
    fig, axes = plt.subplots(len(fns), len(panels), figsize=(2.6 * len(panels), 2.0 * len(fns)),
                             squeeze=False, sharey=True)
    for i, fn in enumerate(fns):
        for j, (dev, dtype) in enumerate(panels):
            ax = axes[i, j]
            sel = [r for r in rows if r["function"] == fn and r["device_name"] == dev and r["dtype"] == dtype]
            for dim in sorted({r["dim"] for r in sel}):
                pts = sorted((r["concurrent_runs"], r["speedup"]) for r in sel if r["dim"] == dim)
                ax.plot(*zip(*pts), marker="o", markersize=3.5, linewidth=1.5,
                        color=DIM_RAMP.get(dim, TEXT2), label=f"{dim}D")
                ax.annotate(f"{dim}D", pts[-1], textcoords="offset points", xytext=(4, 0), fontsize=7,
                            color=TEXT2, va="center")
            ax.axhline(1.0, color=AXIS, linewidth=0.8)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"{get_benchmark(fn).title} — {dev}, {dtype}")
            if i == len(fns) - 1:
                ax.set_xlabel("concurrent runs per batch")
            if j == 0:
                ax.set_ylabel("speed-up vs. VOA")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels))
    fig.tight_layout()
    paths = _save(fig, figdir, "speedup")
    plt.close(fig)
    return paths
