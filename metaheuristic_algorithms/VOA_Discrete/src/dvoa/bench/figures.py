"""Figures of a results folder (``dvoa-bench figures --out results/main``), for the paper and for
inspection. Every figure is computed from ``runs.jsonl`` only and written as vector PDF and PNG.

* ``convergence``: median gap to the reference value (with the inter-quartile band) against the
  fraction of the evaluation budget, on the median-size test instance of each problem.
* ``ranks``: average ranks of the per-instance mean gaps with the Nemenyi critical difference
  (alpha = 0.05), one panel per problem.
* ``gap_ecdf``: share of instances whose mean gap is at most x, per problem.
* ``ablation``: per-instance Mann-Whitney outcomes of DVOA against its variants (wins, no
  significant difference, losses).
* ``dynamics``: DVOA's population size, intensity and mean strong change (kick moves, after the
  basin floor) during a run (needs runs that recorded ``info.dynamics``).
* ``runtime``: mean wall-clock seconds per run against instance size (log-log).

Colours are fixed per algorithm and every series also has its own marker and line style, so the
figures stay readable in grayscale print and for colour-blind readers. Requires matplotlib
(``pip install -e ".[figures]"``).
"""
from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import rankdata

from . import stats
from .runner import load_runs
from .suites import size

KIND_ORDER = ["tsp", "cvrp", "qap", "gap", "top", "pfsp", "mkp"]
KIND_LABEL = {"tsp": "TSP", "cvrp": "CVRP", "qap": "QAP", "gap": "GAP", "top": "TOP", "pfsp": "PFSP",
              "mkp": "MKP"}

# Fixed identity per algorithm (validated categorical order; never re-assigned by rank).
STYLE = {
    "dvoa":   dict(color="#257de0", marker="o", ls="-",  label="DVOA"),
    "ils":    dict(color="#f47230", marker="s", ls="--", label="ILS"),
    "ma":     dict(color="#00b894", marker="^", ls="-.", label="MA"),
    "sa":     dict(color="#f2a600", marker="v", ls=":",  label="SA"),
    "lahc":   dict(color="#ee7fac", marker="P", ls=(0, (5, 1)), label="LAHC"),
    "mls":    dict(color="#008a17", marker="D", ls=(0, (1, 2)), label="MLS"),
    "dvoa-nocoinf":  dict(color="#6a4ce2", marker="<", ls="--", label="DVOA, no co-infection"),
    "dvoa-noadapt":  dict(color="#6a4ce2", marker=">", ls=":",  label="DVOA, no adaptation"),
    "dvoa-noimmune": dict(color="#6a4ce2", marker="X", ls="-.", label="DVOA, no immune system"),
    "dvoa-noint":    dict(color="#6a4ce2", marker="P", ls="-.", label="DVOA, no intensity"),
    "dvoa-nobasin":  dict(color="#6a4ce2", marker="h", ls=":",  label="DVOA, no basin floor"),
    "dvoa-nodrift":  dict(color="#6a4ce2", marker="d", ls="--", label="DVOA, no plateau drift"),
    "dvoa-nors":     dict(color="#6a4ce2", marker="*", ls=(0, (5, 1)), label="DVOA, no restart"),
}
MAIN = ["dvoa", "ils", "ma", "sa", "lahc", "mls"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def _width(res) -> float:
    """Figure width in inches: a 7-inch text width, wider when there are many problem panels."""
    return max(7.0, 1.45 * len(res.kinds))


GAP_FLOOR = 1e-3  # gaps below this (including 0) are drawn at the floor of the log axis


def _fmt_gap(v, _pos=None) -> str:
    if v <= GAP_FLOOR * 1.0001:
        return "≤0.001"
    return f"{v:g}"


def _log_gap_axis(ax, which: str) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axis = ax.yaxis if which == "y" else ax.xaxis
    (ax.set_yscale if which == "y" else ax.set_xscale)("log")
    lo, hi = (ax.get_ylim() if which == "y" else ax.get_xlim())
    inside = lambda ts: [t for t in ts if lo * 0.999 <= t <= hi * 1.001]
    ticks = inside((GAP_FLOOR, 0.01, 0.1, 1, 10, 100))
    if len(ticks) < 3:  # narrow range: add 2 and 5 steps
        ticks = inside((GAP_FLOOR, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100))
    ticks = ticks or [GAP_FLOOR]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(_fmt_gap))
    axis.set_minor_formatter(NullFormatter())


def _style(name: str) -> Dict:
    return STYLE.get(name, dict(color="#888888", marker="o", ls="-", label=name))


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })
    return plt


def _save(fig, out: Path, name: str) -> List[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=0.03)
    fig.savefig(paths[1], dpi=200, bbox_inches="tight", pad_inches=0.03)
    return paths


class Results:
    """Runs of one folder indexed by (kind, instance, algorithm)."""

    def __init__(self, rows: List[Dict]):
        self.rows = defaultdict(list)
        for r in rows:
            self.rows[(r["kind"], r["instance"], r["algorithm"])].append(r)
        self.kinds = [k for k in KIND_ORDER if any(key[0] == k for key in self.rows)]
        self.algorithms = sorted({a for _, _, a in self.rows})

    def instances(self, kind: str, algorithms: Sequence[str]) -> List[str]:
        insts = {i for k, i, _ in self.rows if k == kind}
        return sorted(i for i in insts if all(self.rows.get((kind, i, a)) for a in algorithms))

    def mean_gap(self, kind: str, inst: str, alg: str) -> float:
        rs = self.rows[(kind, inst, alg)]
        if not rs or any(not r["feasible"] or r["gap_percent"] is None for r in rs):
            return np.inf
        return float(np.mean([r["gap_percent"] for r in rs]))

    def keys(self, kind: str, inst: str, alg: str) -> List[float]:
        out = []
        for r in self.rows[(kind, inst, alg)]:
            if not r["feasible"]:
                out.append(np.inf)
            else:
                out.append(r["best_value"] if r["sense"] == "min" else -r["best_value"])
        return out


def _present(res: Results, wanted: Sequence[str]) -> List[str]:
    return [a for a in wanted if a in res.algorithms]


def fig_convergence(res: Results, out: Path, algorithms: Sequence[str] = MAIN):
    plt = _setup()
    algs = _present(res, algorithms)
    grid = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, len(res.kinds), figsize=(_width(res), 1.9), squeeze=False)
    for ax, kind in zip(axes[0], res.kinds):
        insts = res.instances(kind, algs)
        if not insts:
            continue
        inst = sorted(insts, key=lambda i: (size(kind, i), i))[len(insts) // 2]
        for a in algs:
            curves = []
            for r in res.rows[(kind, inst, a)]:
                ref, sign = r["best_known"], (1 if r["sense"] == "min" else -1)
                tr = np.asarray(r["trace"], float)
                if ref is None or tr.size == 0:
                    continue
                frac = tr[:, 0] / r["task"]["max_evals"]
                gap = 100.0 * sign * (tr[:, 2] - ref) / abs(ref)
                idx = np.searchsorted(frac, grid, side="right") - 1
                curves.append(np.where(idx >= 0, np.maximum(gap[np.clip(idx, 0, None)], GAP_FLOOR), np.nan))
            if not curves:
                continue
            c = np.vstack(curves)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # before a run's first feasible value
                med, lo, hi = [np.nanpercentile(c, q, axis=0) for q in (50, 25, 75)]
            st = _style(a)
            ax.fill_between(grid, lo, hi, color=st["color"], alpha=0.15, lw=0)
            ax.plot(grid, med, color=st["color"], ls=st["ls"], label=st["label"],
                    marker=st["marker"], markevery=20, ms=3.5)
        _log_gap_axis(ax, "y")
        ax.set_title(f"{KIND_LABEL[kind]}: {inst}")
        ax.set_xlabel("budget fraction")
        ax.set_xlim(0, 1)
    axes[0][0].set_ylabel("gap to reference (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout(w_pad=0.6)
    return _save(fig, out, "convergence")


def average_ranks(res: Results, kind: str, algs: Sequence[str]):
    insts = res.instances(kind, algs)
    table = np.array([[res.mean_gap(kind, i, a) for a in algs] for i in insts])
    ranks = np.vstack([rankdata(row) for row in table]) if len(insts) else np.zeros((0, len(algs)))
    return ranks.mean(axis=0), len(insts)


def fig_ranks(res: Results, out: Path, algorithms: Sequence[str] = MAIN, name: str = "ranks"):
    """Critical-difference diagram per problem: average rank of each algorithm, the Nemenyi
    critical difference (alpha = 0.05), and thick bars joining algorithms whose average ranks
    differ by less than it (no significant difference under that test)."""
    plt = _setup()
    algs = _present(res, algorithms)
    k = len(algs)
    fig, axes = plt.subplots(1, len(res.kinds), figsize=(_width(res), 2.0), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], res.kinds):
        avg, n = average_ranks(res, kind, algs)
        cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6.0 * max(n, 1)))
        order = list(np.argsort(avg))
        ax.grid(False)
        ax.set_xlim(0.5, len(order) + 0.5)
        ax.set_ylim(k + 0.3, 0.5)
        for row, i in enumerate(order, start=1):
            st = _style(algs[i])
            ax.hlines(row, 0.5, avg[i], color=GRID, lw=0.8, zorder=0)
            ax.plot(avg[i], row, marker=st["marker"], color=st["color"], ms=6.5, mec="white", mew=0.8, ls="")
            ax.text(0.55, row - 0.28, f"{st['label']}  {avg[i]:.2f}", fontsize=6.8, color=INK, va="bottom")
        cliques, x = [], 0
        for a_ in range(k):
            b_ = a_
            while b_ + 1 < k and avg[order[b_ + 1]] - avg[order[a_]] < cd:
                b_ += 1
            if b_ > a_ and not any(c0 <= a_ and b_ <= c1 for c0, c1 in cliques):
                cliques.append((a_, b_))
        for c0, c1 in cliques:
            xs = len(order) + 0.25 - 0.18 * x
            ax.plot([xs, xs], [c0 + 1, c1 + 1], color=INK, lw=2.2, solid_capstyle="round")
            x += 1
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks(range(1, k + 1))
        ax.set_title(f"{KIND_LABEL[kind]}\nN = {n}, CD = {cd:.2f}", fontsize=8)
    fig.supxlabel("average rank of the per-instance mean gap (1 = best); vertical bars join algorithms "
                  "not significantly different (Nemenyi, α = 0.05)", fontsize=7, y=0.0)
    fig.tight_layout(w_pad=0.8)
    return _save(fig, out, name)


def fig_gap_ecdf(res: Results, out: Path, algorithms: Sequence[str] = MAIN):
    plt = _setup()
    algs = _present(res, algorithms)
    fig, axes = plt.subplots(1, len(res.kinds), figsize=(_width(res), 1.9), squeeze=False, sharey=True)
    for ax, kind in zip(axes[0], res.kinds):
        insts = res.instances(kind, algs)
        for a in algs:
            g = np.sort([res.mean_gap(kind, i, a) for i in insts])
            g = np.maximum(g, GAP_FLOOR)  # zero gaps are drawn at the left edge of the log axis
            y = np.arange(1, len(g) + 1) / len(g)
            st = _style(a)
            ax.step(np.r_[GAP_FLOOR * 0.8, g], np.r_[0, y], where="post", color=st["color"], ls=st["ls"],
                    label=st["label"])
        ax.set_xscale("log")
        ax.set_xlim(GAP_FLOOR * 0.8, None)
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
        ax.xaxis.set_major_locator(FixedLocator([GAP_FLOOR, 0.1, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_gap))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{KIND_LABEL[kind]} ({len(insts)})")
    axes[0][0].set_ylabel("share of instances")
    fig.supxlabel("mean gap to the reference value (%), log scale; ≤0.001 includes 0", fontsize=8, y=0.02)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout(w_pad=0.6)
    return _save(fig, out, "gap_ecdf")


def fig_ablation(res: Results, out: Path, ref: str = "dvoa",
                 variants: Sequence[str] = ("dvoa-nocoinf", "dvoa-noadapt", "dvoa-noimmune",
                                            "dvoa-noint", "dvoa-nobasin", "dvoa-nodrift",
                                            "dvoa-nors")):
    """Diverging bars: instances where the full DVOA is significantly better (right) or worse
    (left) than each variant; the grey middle is no significant difference."""
    plt = _setup()
    vs = _present(res, variants)
    if ref not in res.algorithms or not vs:
        return []
    fig, axes = plt.subplots(1, len(res.kinds), figsize=(_width(res), 0.32 * len(vs) + 0.9), sharey=True,
                             squeeze=False)
    for ax, kind in zip(axes[0], res.kinds):
        insts = res.instances(kind, [ref] + list(vs))
        n = max(1, len(insts))
        # Same test as the report: on each instance the full DVOA is compared with all
        # variants at once, Holm-corrected over those comparisons.
        counts = {v: [0, 0] for v in vs}
        for i in insts:
            cmp = stats.instance_comparison({a: res.keys(kind, i, a) for a in [ref] + list(vs)}, ref)
            for v in vs:
                counts[v][0] += cmp[v][0] == "+"
                counts[v][1] += cmp[v][0] == "-"
        for y, v in enumerate(vs):
            w, l = counts[v]
            ax.barh(y, w / n, left=0, color="#257de0", height=0.62, edgecolor="white", lw=1)
            ax.barh(y, -l / n, left=0, color="#ec4647", height=0.62, edgecolor="white", lw=1)
            ax.text(w / n + 0.02, y, str(w), va="center", fontsize=6.5, color=INK)
            ax.text(-l / n - 0.02, y, str(l), va="center", ha="right", fontsize=6.5, color=INK)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xticks([-1, 0, 1])
        ax.set_xticklabels(["100%", "0", "100%"])
        ax.set_title(f"{KIND_LABEL[kind]} ({len(insts)})")
    axes[0][0].set_yticks(range(len(vs)))
    axes[0][0].set_yticklabels([_style(v)["label"].replace("DVOA, ", "") for v in vs])
    axes[0][0].invert_yaxis()
    fig.text(0.5, -0.04, "share of instances: full DVOA significantly worse (left, red) / better "
             "(right, blue) than the variant; Mann-Whitney U, Holm, α = 0.05", ha="center",
             fontsize=7, color=INK2)
    fig.tight_layout(w_pad=0.5)
    return _save(fig, out, "ablation")


def fig_dynamics(res: Results, out: Path, alg: str = "dvoa"):
    plt = _setup()
    rows = {k: [] for k in res.kinds}
    for (kind, inst, a), rs in res.rows.items():
        if a == alg:
            rows[kind] += [r for r in rs if r.get("info", {}).get("dynamics")]
    kinds = [k for k in res.kinds if rows[k]]
    if not kinds:
        return []
    grid = np.linspace(0, 1, 51)
    panels = [("population size", 1), ("intensity $I$", 2), ("mean strong change\n(kick moves)", 3),
              ("co-infection\nprobability $p$", 4)]
    fig, axes = plt.subplots(len(panels), len(kinds), figsize=(_width(res), 5.4), sharex=True, squeeze=False)
    for col, kind in enumerate(kinds):
        insts = sorted({r["instance"] for r in rows[kind]}, key=lambda i: (size(kind, i), i))
        inst = insts[len(insts) // 2]
        rs = [r for r in rows[kind] if r["instance"] == inst]
        for row, (label, j) in enumerate(panels):
            ax = axes[row][col]
            curves = []
            for r in rs:
                d = np.asarray(r["info"]["dynamics"], float)
                frac = d[:, 0] / r["task"]["max_evals"]
                idx = np.clip(np.searchsorted(frac, grid, side="right") - 1, 0, len(d) - 1)
                curves.append(d[idx, j])
            c = np.vstack(curves)
            med, lo, hi = (np.percentile(c, q, axis=0) for q in (50, 25, 75))
            ax.fill_between(grid, lo, hi, color="#257de0", alpha=0.18, lw=0)
            ax.plot(grid, med, color="#257de0")
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"{KIND_LABEL[kind]}: {inst}")
            if row == len(panels) - 1:
                ax.set_xlabel("fraction of budget")
    fig.tight_layout(h_pad=0.4, w_pad=0.5)
    return _save(fig, out, "dynamics")


def fig_runtime(res: Results, out: Path, algorithms: Sequence[str] = MAIN):
    plt = _setup()
    algs = _present(res, algorithms)
    fig, axes = plt.subplots(1, len(res.kinds), figsize=(_width(res), 1.9), squeeze=False)
    for ax, kind in zip(axes[0], res.kinds):
        insts = res.instances(kind, algs)
        xs = np.array([size(kind, i) for i in insts], float)
        for a in algs:
            ys = np.array([np.mean([r["seconds"] for r in res.rows[(kind, i, a)]]) for i in insts])
            st = _style(a)
            ax.plot(xs, ys, ls="", marker=st["marker"], color=st["color"], ms=3, alpha=0.8,
                    mec="white", mew=0.3, label=st["label"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(KIND_LABEL[kind])
        ax.set_xlabel("instance size n")
    axes[0][0].set_ylabel("seconds per run")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.10),
               markerscale=1.8)
    fig.tight_layout(w_pad=0.6)
    return _save(fig, out, "runtime")


def make_all(folder: Path, out: Optional[Path] = None) -> List[Path]:
    folder = Path(folder)
    out = Path(out) if out else folder / "figures"
    res = Results(load_runs(folder / "runs.jsonl"))
    paths: List[Path] = []
    paths += fig_convergence(res, out)
    paths += fig_ranks(res, out)
    paths += fig_gap_ecdf(res, out)
    paths += fig_ablation(res, out)
    paths += fig_dynamics(res, out)
    paths += fig_runtime(res, out)
    return paths
