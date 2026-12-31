"""Specialised state-of-the-art solvers as references for the TSP and CVRP instances.

* CVRP: HGS-CVRP (Vidal 2022), built by scripts/sota/build.sh. Each instance is solved with 10
  seeds and a CPU-time limit equal to DVOA's mean run time on that instance (from the results
  folders given), so that both methods get the same time. Distances are rounded as in set X
  (``-round 1``). The routes HGS writes are re-scored with this package's CVRP model (capacity
  checked, cost recomputed); the run fails if the two costs differ.
* TSP: LKH-3 (Helsgaun 2017) through the ``elkai`` package (LKH-3 with default parameters, no
  time limit or seed option; deterministic). One call with RUNS = 1 and one with RUNS = 10 per
  instance; the tour length is recomputed with this package's TSP model.

Usage (from the repository root, after the main runs):
    python scripts/sota/run_sota.py --results results/main results/heldout --out results/sota
Writes ``runs.jsonl`` (one line per solver call) and ``REPORT.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dvoa.instances import DATA
from dvoa.problems import load

ROOT = Path(__file__).resolve().parents[2]
HGS = ROOT / "external" / "hgs" / "hgs"
SEEDS = range(10)


def dvoa_stats(folders):
    """instance -> (kind, mean seconds, mean gap %) of DVOA over the runs in the folders."""
    acc = defaultdict(lambda: [None, [], []])
    for folder in folders:
        path = Path(folder) / "runs.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["algorithm"] != "dvoa" or r["kind"] not in ("tsp", "cvrp"):
                continue
            a = acc[r["instance"]]
            a[0] = r["kind"]
            a[1].append(r["seconds"])
            if r["gap_percent"] is not None:
                a[2].append(r["gap_percent"])
    return {i: (k, float(np.mean(s)), float(np.mean(g)) if g else None) for i, (k, s, g) in acc.items()}


def run_hgs(args):
    inst, seed, limit = args
    p = load("cvrp", inst)
    with tempfile.TemporaryDirectory() as tmp:
        sol = Path(tmp) / "out.sol"
        t0 = time.perf_counter()
        subprocess.run([str(HGS), str(DATA / "cvrp" / f"{inst}.vrp"), str(sol), "-t", f"{limit:.3f}",
                        "-seed", str(seed), "-round", "1", "-log", "0"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        seconds = time.perf_counter() - t0
        text = sol.read_text()
    routes = [[int(x) for x in line.split(":", 1)[1].split()]
              for line in text.splitlines() if line.startswith("Route")]
    reported = float(re.search(r"Cost\s+([0-9.]+)", text).group(1))
    served = sorted(c for r in routes for c in r)
    assert served == list(range(1, p.size + 1)), f"{inst}: HGS solution does not serve every customer once"
    cost = 0.0
    for r in routes:
        assert p.q[r].sum() <= p.Q, f"{inst}: HGS route over capacity"
        nodes = [0] + r + [0]
        cost += float(sum(p.D[a, b] for a, b in zip(nodes, nodes[1:])))
    assert abs(cost - reported) < 1e-6, f"{inst}: re-scored cost {cost} != reported {reported}"
    return {"solver": "hgs", "kind": "cvrp", "instance": inst, "seed": seed, "time_limit": limit,
            "value": cost, "seconds": seconds, "best_known": p.best_known,
            "gap_percent": p.gap_percent(cost)}


def run_lkh(args):
    inst, runs = args
    import elkai
    p = load("tsp", inst)
    t0 = time.perf_counter()
    tour = elkai.DistanceMatrix(p.D.astype(int).tolist()).solve_tsp(runs=runs)[:-1]
    seconds = time.perf_counter() - t0
    assert sorted(tour) == list(range(p.size))
    value = p.key(np.asarray(tour, dtype=np.int64))
    return {"solver": f"lkh-{runs}", "kind": "tsp", "instance": inst, "seed": None, "runs": runs,
            "value": value, "seconds": seconds, "best_known": p.best_known,
            "gap_percent": p.gap_percent(value)}


def report(rows, dv, out: Path):
    by = defaultdict(list)
    for r in rows:
        by[(r["kind"], r["instance"], r["solver"])].append(r)
    lines = ["# Specialised solvers", "",
             "Mean gap to the best known value in % and mean time in seconds. HGS-CVRP: 10 seeds, "
             "time limit = DVOA's mean time on the instance. LKH-3 (elkai): deterministic, RUNS = 1 "
             "and RUNS = 10. DVOA: mean over its 30 runs (results folders).", ""]
    for kind, solvers in (("cvrp", ["hgs"]), ("tsp", ["lkh-1", "lkh-10"])):
        insts = sorted({i for (k, i, _) in by if k == kind}, key=lambda i: (load(kind, i).size, i))
        if not insts:
            continue
        lines += [f"## {kind.upper()}", "",
                  "| Instance | BKS | DVOA gap | DVOA s | " + " | ".join(f"{s} gap | {s} s" for s in solvers) + " |",
                  "|---|---|---|---|" + "---|---|" * len(solvers)]
        means = defaultdict(list)
        for i in insts:
            k, t, g = dv.get(i, (kind, float("nan"), None))
            cells = [i, f"{by[(kind, i, solvers[0])][0]['best_known']:g}",
                     "–" if g is None else f"{g:.2f}", f"{t:.1f}"]
            if g is not None:
                means["dvoa"].append(g)
            for s in solvers:
                rs = by[(kind, i, s)]
                gg = float(np.mean([r["gap_percent"] for r in rs]))
                means[s].append(gg)
                cells += [f"{gg:.2f}", f"{np.mean([r['seconds'] for r in rs]):.1f}"]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "Mean over the instances: " + ", ".join(f"{s} {np.mean(v):.2f}%" for s, v in means.items()), ""]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results/main", "results/heldout"])
    ap.add_argument("--out", default="results/sota")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dv = dvoa_stats(a.results)
    path = out / "runs.jsonl"
    done = set()
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows.append(r)
            done.add((r["solver"], r["instance"], r.get("seed"), r.get("runs")))
    hgs_tasks = [(i, s, max(1.0, t)) for i, (k, t, _) in sorted(dv.items()) if k == "cvrp"
                 for s in SEEDS if ("hgs", i, s, None) not in done]
    lkh_tasks = [(i, r) for i, (k, _, _) in sorted(dv.items()) if k == "tsp"
                 for r in (1, 10) if (f"lkh-{r}", i, None, r) not in done]
    print(f"{len(hgs_tasks)} HGS runs and {len(lkh_tasks)} LKH runs to execute -> {path}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(path, "a") as fh:
        for fn, tasks in ((run_hgs, hgs_tasks), (run_lkh, lkh_tasks)):
            for row in ex.map(fn, tasks):
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
    report(rows, dv, out)
    print(f"wrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
