"""Summary tables and REPORT.md from runs.jsonl."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..problems import KINDS
from .stats import friedman, instance_comparison

REF = "dvoa"
MAIN = ("dvoa", "ils", "ma", "sa", "lahc", "mls")
ABLATION = ("dvoa", "dvoa-nocoinf", "dvoa-noadapt", "dvoa-noimmune", "dvoa-noint", "dvoa-nobasin", "dvoa-nodrift", "dvoa-nors")


def _oriented(r: Dict) -> float:
    if not r["feasible"]:
        return np.inf
    return r["best_value"] if r["sense"] == "min" else -r["best_value"]


def summarise(rows: List[Dict]) -> List[Dict]:
    groups = defaultdict(list)
    for r in rows:
        t = r["task"]
        groups[(t["kind"], t["instance"], t["algorithm"], t["max_evals"], t["base_seed"])].append(r)
    out = []
    for (kind, inst, alg, evals, seed), rs in sorted(groups.items()):
        vals = np.array([r["best_value"] for r in rs if r["feasible"]], dtype=float)
        gaps = np.array([r["gap_percent"] for r in rs if r["gap_percent"] is not None], dtype=float)
        sense = rs[0]["sense"]
        bk = rs[0]["best_known"]
        hits = 0
        if bk is not None and len(vals):
            hits = int(np.sum(vals <= bk + 1e-6) if sense == "min" else np.sum(vals >= bk - 1e-6))
        out.append({
            "kind": kind, "instance": inst, "algorithm": alg, "max_evals": evals, "base_seed": seed,
            "runs": len(rs), "feasible_runs": int(len(vals)), "sense": sense,
            "best_known": bk, "best_known_status": rs[0]["best_known_status"],
            "mean": float(vals.mean()) if len(vals) else None,
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
            "best": (float(vals.min()) if sense == "min" else float(vals.max())) if len(vals) else None,
            "worst": (float(vals.max()) if sense == "min" else float(vals.min())) if len(vals) else None,
            "median": float(np.median(vals)) if len(vals) else None,
            "mean_gap": float(gaps.mean()) if len(gaps) else None,
            "best_gap": float(gaps.min()) if len(gaps) else None,
            "hits": hits,
            "mean_seconds": float(np.mean([r["seconds"] for r in rs])),
        })
    return out


def write_summary(rows: List[Dict], path: Path) -> List[Dict]:
    s = summarise(rows)
    if s:
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(s[0]))
            w.writeheader()
            w.writerows(s)
    return s


def _fmt(x: Optional[float], d: int = 2) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _section(rows: List[Dict], kind: str, algs: Sequence[str], title: str, ref: str = REF) -> List[str]:
    by = defaultdict(lambda: defaultdict(list))  # inst -> alg -> oriented values
    meta = {}
    for r in rows:
        t = r["task"]
        if t["kind"] == kind and t["algorithm"] in algs:
            by[t["instance"]][t["algorithm"]].append(r)
            meta[t["instance"]] = r
    insts = sorted(by, key=lambda i: (len(meta[i]["best_solution"] or []), i))  # by size, then name
    insts = [i for i in insts if all(a in by[i] for a in algs)]
    if not insts:
        return []
    others = [a for a in algs if a != ref]
    lines = [f"### {title}", "",
             "Mean gap to the best known value in % over the runs (best run in brackets). "
             f"Marks after a mean: comparison of `{ref}` with that algorithm on the instance "
             f"(Mann-Whitney U, Holm, α = 0.05): **+** `{ref}` significantly better, **−** worse, "
             "**=** no significant difference. Bold: lowest mean on the instance.", "",
             "| Instance | BKS | " + " | ".join(f"`{a}`" for a in algs) + " |",
             "|---|---|" + "---|" * len(algs)]
    wtl = {a: [0, 0, 0] for a in others}
    table = []
    for inst in insts:
        r0 = meta[inst]
        sense = r0["sense"]
        bk = r0["best_known"]
        vals = {a: [_oriented(r) for r in by[inst][a]] for a in algs}
        cmp = instance_comparison(vals, ref)
        means = {}
        cells = []
        for a in algs:
            rs = by[inst][a]
            gaps = [r["gap_percent"] for r in rs if r["gap_percent"] is not None]
            feas = sum(r["feasible"] for r in rs)
            v = np.array(vals[a])
            # per-problem tests use the mean gap (scale-free); an infeasible run makes it +inf
            means[a] = float(np.mean(gaps)) if feas == len(rs) and len(gaps) == len(rs) else np.inf
            if bk is not None and gaps:
                best = min(gaps)
                cell = f"{_fmt(np.mean(gaps))} ({_fmt(best)})"
            else:
                fv = v[np.isfinite(v)]
                mean_value = fv.mean() if sense == "min" else -fv.mean()
                cell = _fmt(mean_value, 1) if len(fv) else "–"
            if feas < len(rs):
                cell += f" [{feas}/{len(rs)} feasible]"
            cells.append(cell)
        table.append([means[a] for a in algs])
        low = min(means.values())
        for k, a in enumerate(algs):
            if means[a] == low and np.isfinite(low):
                cells[k] = f"**{cells[k]}**"
            if a != ref:
                sym = cmp[a][0]
                cells[k] += f" {'+' if sym == '+' else ('−' if sym == '-' else '=')}"
                wtl[a][{"+": 0, "=": 1, "-": 2}[sym]] += 1
        status = r0["best_known_status"]
        bks = "–" if bk is None else (f"{bk:g}" + ("" if status == "optimal" else "*"))
        lines.append(f"| {inst} | {bks} | " + " | ".join(cells) + " |")
    lines += ["", "\\* best known, not proven optimal.", ""]
    lines += [f"| `{ref}` vs | better | no sig. difference | worse |", "|---|---|---|---|"]
    lines += [f"| `{a}` | {w[0]} | {w[1]} | {w[2]} |" for a, w in wtl.items()]
    T = np.array(table, dtype=float)
    with_inf = int((~np.all(np.isfinite(T), axis=1)).sum())
    if len(T) >= 2:
        f = friedman(T, list(algs), ref)
        lines += ["", f"Over {f['instances']} instances (mean gap; {with_inf} instances with an "
                  "infeasible run, counted as the worst result): average rank (1 = best) "
                  + ", ".join(f"`{a}` {r:.2f}" for a, r in f["avg_rank"].items())
                  + (f"; Friedman p = {f['friedman_p']:.3g}" if "friedman_p" in f else "")
                  + f"; Wilcoxon signed-rank, Holm, `{ref}` vs "
                  + ", ".join(f"`{a}` p = {p:.3g}" for a, p in f["wilcoxon_holm"].items()) + "."]
    lines.append("")
    return lines


def write_report(rows: List[Dict], out: Path, title: str = "DVOA benchmark") -> Path:
    write_summary(rows, out / "summary.csv")
    meta = json.loads((out / "metadata.json").read_text()) if (out / "metadata.json").exists() else []
    env = meta[-1] if meta else {}
    kinds = [k for k in KINDS if any(r["task"]["kind"] == k for r in rows)]
    lines = [f"# {title}", "",
             f"Generated by `dvoa-bench report` from {len(rows)} runs in `runs.jsonl`. "
             f"Software: dvoa {env.get('dvoa_version', '?')}, Python {env.get('python', '?')}, "
             f"NumPy {env.get('numpy', '?')}, numba {env.get('numba', '?')}, "
             f"SciPy {env.get('scipy', '?')}; {env.get('platform', '?')}.", ""]
    algs_present = {r["task"]["algorithm"] for r in rows}
    for kind in kinds:
        lines += [f"## {kind.upper()}", ""]
        main = [a for a in MAIN if a in algs_present]
        if REF in main and len(main) > 1:
            lines += _section(rows, kind, main, f"{kind.upper()}: DVOA and baselines")
        abl = [a for a in ABLATION if a in algs_present]
        if REF in abl and len(abl) > 1:
            lines += _section(rows, kind, abl, f"{kind.upper()}: ablation")
        nols = [a for a in algs_present if a.endswith("-nols")]
        if "dvoa-nols" in nols and len(nols) > 1:
            lines += _section(rows, kind, ["dvoa-nols"] + sorted(a for a in nols if a != "dvoa-nols"),
                              f"{kind.upper()}: without local search", ref="dvoa-nols")
    # time
    lines += ["## Mean run time (seconds)", "", "| Problem | " + " | ".join(f"`{a}`" for a in sorted(algs_present)) + " |",
              "|---|" + "---|" * len(algs_present)]
    for kind in kinds:
        cells = []
        for a in sorted(algs_present):
            s = [r["seconds"] for r in rows if r["task"]["kind"] == kind and r["task"]["algorithm"] == a]
            cells.append(_fmt(np.mean(s)) if s else "–")
        lines.append(f"| {kind.upper()} | " + " | ".join(cells) + " |")
    path = out / "REPORT.md"
    path.write_text("\n".join(lines) + "\n")
    return path
