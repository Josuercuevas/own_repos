"""Experiment harness reproducing the protocol of Dissertation Sec. 5.3.

Protocol: 16 benchmarks, dimensions 30 / 100 / 1000, stopping criterion 1e6 / 2e6 / 5e6 FEs,
30 independent runs, absolute error |F(x) - F(x*)|.

Every run gets its own seed derived deterministically from (base seed, algorithm, function,
dimension, run index, shifted), so any single run can be re-executed in isolation and gives
bit-identical results on the same platform. Results are appended to ``runs.jsonl``; re-running
the same command skips runs that are already present (resumable).

Usage::

    savoa-experiment run --dims 30 --workers 14 --out results/main
    savoa-experiment report --out results/main
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from . import __version__
from .benchmarks import get_benchmark, random_shift
from .problem import Problem
from .reference import FUNCTION_ORDER, MAX_FES, RUNS, VOA_SETTINGS
from .savoa import SaVOA, SaVOAConfig
from .voa import VOA, VOAConfig

ALGORITHMS = ("savoa", "savoa-literal", "voa")


def _parse_options(text: str) -> Dict[str, object]:
    """Parse ``k=v;k=v`` into SaVOAConfig keyword arguments (ints/floats converted)."""
    opts: Dict[str, object] = {}
    for item in filter(None, text.split(";")):
        k, v = item.split("=", 1)
        for cast in (int, float):
            try:
                opts[k.strip()] = cast(v)
                break
            except ValueError:
                continue
        else:
            opts[k.strip()] = v.strip()
    return opts


def make_algorithm(name: str, function: str, dim: int):
    """``savoa``, ``savoa-literal``, ``voa``, or ``savoa[key=value;...]`` for any SaVOAConfig
    field (used by the sensitivity study), e.g. ``savoa[growth_reset=immediate;initial_delta=0.1]``."""
    if name.startswith("savoa[") and name.endswith("]"):
        return SaVOA(SaVOAConfig(**_parse_options(name[len("savoa["):-1])))
    if name == "savoa":
        return SaVOA(SaVOAConfig(delta_update="lognormal"))
    if name == "savoa-literal":
        return SaVOA(SaVOAConfig(delta_update="literal"))
    if name == "voa":
        settings = VOA_SETTINGS.get(dim, {}).get(function)
        if settings is None:
            return VOA(VOAConfig())
        s, gs, gc = settings
        return VOA(VOAConfig(n_strong=s, growth_rate_strong=gs, growth_rate_common=gc))
    raise ValueError(f"unknown algorithm {name!r}; choose from {ALGORITHMS}")


def _stable_id(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


@dataclass(frozen=True)
class Task:
    algorithm: str
    function: str
    dim: int
    run: int
    max_fes: int
    shifted: bool
    base_seed: int

    @property
    def key(self) -> str:
        return f"{self.algorithm}|{self.function}|{self.dim}|{self.run}|{self.max_fes}|{int(self.shifted)}"

    def seed_sequence(self) -> np.random.SeedSequence:
        return np.random.SeedSequence(
            entropy=self.base_seed,
            spawn_key=(_stable_id(self.algorithm), _stable_id(self.function), self.dim, self.run,
                       int(self.shifted)),
        )

    def shift_vector(self) -> Optional[np.ndarray]:
        """The location shift depends only on (function, dim, run), so all algorithms face
        the same shifted instance in a given run."""
        if not self.shifted:
            return None
        ss = np.random.SeedSequence(entropy=self.base_seed,
                                    spawn_key=(_stable_id("shift"), _stable_id(self.function), self.dim, self.run))
        return random_shift(get_benchmark(self.function), self.dim, np.random.default_rng(ss))


def execute(task: Task) -> Dict:
    bench = get_benchmark(task.function)
    problem = Problem(bench, task.dim, task.max_fes, shift=task.shift_vector())
    algo = make_algorithm(task.algorithm, task.function, task.dim)
    t0 = time.perf_counter()
    res = algo.run(problem, np.random.default_rng(task.seed_sequence()))
    elapsed = time.perf_counter() - t0
    return {
        "key": task.key, "algorithm": task.algorithm, "function": task.function, "dim": task.dim,
        "run": task.run, "max_fes": task.max_fes, "shifted": task.shifted, "base_seed": task.base_seed,
        "best_error": res.best_error, "best_f": res.best_f, "f_opt": problem.f_opt, "fes": res.fes,
        "iterations": res.iterations, "seconds": elapsed, "trace": res.trace,
        "diagnostics": res.diagnostics,
    }


def build_tasks(algorithms: Iterable[str], functions: Iterable[str], dims: Iterable[int], runs: int,
                max_fes: Optional[int], shifted: bool, base_seed: int) -> List[Task]:
    if shifted:  # functions whose optimum is not global over R^n cannot be shifted (Schwefel 2.26)
        functions = [f for f in functions if get_benchmark(f).shift_safe]
    return [Task(a, f, d, r, max_fes or MAX_FES.get(d, 10_000 * d), shifted, base_seed)
            for d in dims for f in functions for a in algorithms for r in range(runs)]


def load_runs(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_metadata(out: Path, args: argparse.Namespace) -> None:
    meta = {
        "savoa_version": __version__, "numpy": np.__version__, "python": sys.version,
        "platform": platform.platform(), "machine": platform.machine(),
        "command": " ".join(sys.argv), "arguments": vars(args),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))


def cmd_run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_file = out / "runs.jsonl"
    done = {r["key"] for r in load_runs(runs_file)}
    tasks = [t for t in build_tasks(args.algorithms, args.functions, args.dims, args.runs, args.max_fes,
                                    args.shifted, args.seed) if t.key not in done]
    write_metadata(out, args)
    print(f"{len(tasks)} runs to execute ({len(done)} already done) -> {runs_file}", flush=True)
    if not tasks:
        return
    t0 = time.time()
    with runs_file.open("a") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done, {time.time() - t0:.0f}s elapsed", flush=True)


def cmd_report(args: argparse.Namespace) -> None:
    from .report import write_report

    out = Path(args.out)
    path = write_report(load_runs(out / "runs.jsonl"), out)
    print(f"report written to {path}")


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="savoa-experiment", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="execute runs (resumable)")
    r.add_argument("--out", required=True)
    r.add_argument("--dims", type=lambda s: [int(x) for x in s.split(",")], default=[30])
    r.add_argument("--algorithms", type=lambda s: s.split(","), default=list(ALGORITHMS))
    r.add_argument("--functions", type=lambda s: s.split(","), default=list(FUNCTION_ORDER))
    r.add_argument("--runs", type=int, default=RUNS)
    r.add_argument("--max-fes", type=int, default=None, help="override the dissertation budget")
    r.add_argument("--shifted", action="store_true", help="random location shift f(x - o)")
    r.add_argument("--seed", type=int, default=20261221)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.set_defaults(func=cmd_run)
    rep = sub.add_parser("report", help="summarise runs.jsonl into REPORT.md / summary.csv")
    rep.add_argument("--out", required=True)
    rep.set_defaults(func=cmd_report)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
