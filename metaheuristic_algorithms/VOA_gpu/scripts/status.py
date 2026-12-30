#!/usr/bin/env python3
"""Progress bars and time left for the runs of a study folder.

    python scripts/status.py results/study              # once
    python scripts/status.py results/study --watch 60   # refresh every 60 s (Ctrl-C to stop)

For every result set (VOA, VOA-GPU-..., IPOP-CMA-ES, GA, ...) and protocol part it counts the
finished runs in runs.jsonl. VOA sets have four parts (30D, 100D, 1000D, 30D shifted); the other
algorithms have no 1000D part. The speed series are listed too: speed/scaling*/ as done or
incomplete (a file DONE marks a complete series), scaling*/ as present. The time left is an estimate: each missing run costs the mean
time of finished runs of the same function and part. If there are none yet, it costs that function's
time at the next lower dimension, scaled by the slowdown measured on the functions already
finished at both dimensions. The total is divided by the number of parallel workers.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

FUNCTIONS = ["sphere", "rosenbrock", "schwefel_2_26", "schwefel_2_21", "schwefel_1_2", "schwefel_2_22",
             "ackley", "levy", "schaffer", "griewank", "rastrigin", "weierstrass", "elliptic",
             "different_powers", "drop_wave", "easom"]
NOT_SHIFTED = {"schwefel_2_26"}  # its optimum is not the minimum over R^n
PARTS = [(30, False), (100, False), (1000, False), (30, True)]       # VOA and VOA-GPU


def parts_of(name: str):
    """The protocol parts of a result set: IPOP-CMA-ES and the baselines are not run at 1000D."""
    return PARTS if name.startswith("VOA") else [p for p in PARTS if p[0] != 1000]
RUNS = 30
BAR = 30


def load(folder: Path):
    """seconds[(function, dim, shifted)] -> per-run seconds of the finished runs."""
    seconds = defaultdict(list)
    path = folder / "runs.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                seconds[(r["function"], r["dim"], r["shifted"])].append(r["seconds"])
    return seconds


def estimate(seconds, fn, dim, shifted):
    """Seconds of one run of (fn, dim, shifted), from the finished runs (see the module docstring)."""
    if seconds.get((fn, dim, shifted)):
        return statistics.mean(seconds[(fn, dim, shifted)])
    if shifted:
        return estimate(seconds, fn, dim, False)
    lower = [d for d, _ in PARTS if d < dim]
    if not lower:
        return None
    low = max(lower)
    ratios = [statistics.mean(seconds[(f, dim, False)]) / statistics.mean(seconds[(f, low, False)])
              for f in FUNCTIONS if seconds.get((f, dim, False)) and seconds.get((f, low, False))]
    base = estimate(seconds, fn, low, False)
    if base is None:
        return None
    return base * (statistics.median(ratios) if ratios else dim / low)


def bar(done, total):
    filled = round(BAR * done / total) if total else 0
    return "█" * filled + "░" * (BAR - filled)


def hms(sec):
    if sec is None:
        return "?"
    if sec < 60:
        return "<1 min"
    h, m = divmod(int(sec) // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def report(out: Path, workers: int) -> str:
    lines = [f"{out}   {datetime.now():%Y-%m-%d %H:%M}", ""]
    finish_all = 0.0
    sets = sorted((p for p in out.iterdir() if (p / "runs.jsonl").exists()), key=lambda p: (p.name != "VOA", p.name))
    for folder in sets:
        seconds = load(folder)
        last = (folder / "runs.jsonl").stat().st_mtime
        ago = hms(time.time() - last).replace("<1 min", "just now")
        w = 1 if "-GPU-" in folder.name and "-cpu-" not in folder.name else workers   # GPU batches run one at a time
        lines.append(f"{folder.name}  (last result {datetime.fromtimestamp(last):%H:%M}, {ago}{'' if ago == 'just now' else ' ago'}; {w} worker{'s' if w > 1 else ''})")
        left_set = 0.0
        for dim, shifted in parts_of(folder.name):
            fns = [f for f in FUNCTIONS if not (shifted and f in NOT_SHIFTED)]
            total = len(fns) * RUNS
            done = sum(min(RUNS, len(seconds.get((f, dim, shifted), []))) for f in fns)
            cost = 0.0
            for f in fns:
                missing = RUNS - min(RUNS, len(seconds.get((f, dim, shifted), [])))
                if missing:
                    one = estimate(seconds, f, dim, shifted)
                    cost = None if one is None or cost is None else cost + missing * one
            left = None if cost is None else cost / w
            left_set = None if left is None or left_set is None else left_set + left
            name = f"{dim}D{' shifted' if shifted else ''}"
            status = "done" if done == total else f"~{hms(left)} left"
            lines.append(f"  {name:13s} {bar(done, total)} {done:4d}/{total}  {100 * done / total:5.1f}%  {status}")
        if left_set is not None and left_set > 0:
            eta = datetime.now() + timedelta(seconds=left_set)
            lines.append(f"  {'all parts':13s} ~{hms(left_set)} left, done around {eta:%H:%M}")
            finish_all = max(finish_all, left_set)
        lines.append("")
    series = sorted(p.parent for p in list(out.glob("scaling*/scaling.jsonl")) + list(out.glob("speed/scaling*/scaling.jsonl")))
    if series:
        lines.append("Speed series: " + ", ".join(
            f"{p.relative_to(out)} " + ("present" if p.parent == out else
                                        "done" if (p / "DONE").exists() else "running or incomplete")
            for p in series))
        lines.append("")
    if finish_all:
        lines.append(f"Everything done around {datetime.now() + timedelta(seconds=finish_all):%H:%M} "
                     f"(estimate; a sleeping computer adds its sleep time)")
    else:
        lines.append("Everything done.")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path, help="study folder, e.g. results/study")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="parallel processes of the running job (default: cores - 1, as the scripts use)")
    p.add_argument("--watch", type=int, default=0, metavar="SECONDS", help="refresh every SECONDS")
    args = p.parse_args()
    while True:
        text = report(args.out, args.workers)
        if not args.watch:
            print(text)
            return 0
        os.system("clear")
        print(text, flush=True)
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
