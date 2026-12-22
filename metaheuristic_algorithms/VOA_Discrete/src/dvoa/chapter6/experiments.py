"""Seeded, parallel, resumable experiment runner and command-line interface.

    dvoa-experiment run    --out results/main [--methods ...] [--instances ...] [--runs 50]
                           [--max-fes 1000000] [--distance real] [--seed 20261222] [--workers N]
    dvoa-experiment report --out results/main
    dvoa-experiment audit                       # checks of the published tables, no runs

Every run has its own seed, derived only from (base seed, method, instance, run), so any single
run can be repeated exactly on the same platform.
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

from .. import __version__
from .encodings import DISSERTATION_METHODS, ENCODINGS
from ..instances import INSTANCES
from .problems import DISTANCES, make_problem
from .reference import CANDIDATES, PROBLEMS, RUNS
from .voa import DiscreteVOA, VOAConfig

DEFAULT_SEED = 20261222
DEFAULT_MAX_FES = 100_000


def candidate_instances(problems: Iterable[str] = PROBLEMS) -> List[str]:
    keys = []
    for p in problems:
        keys += [c[0] for c in CANDIDATES[p] if c[0] is not None]
    return keys


@dataclass(frozen=True)
class Task:
    method: str
    instance: str
    run: int
    max_fes: int
    distance: str
    base_seed: int

    @property
    def key(self) -> str:
        return f"{self.method}|{self.instance}|{self.run}|{self.max_fes}|{self.distance}|{self.base_seed}"

    def seed_sequence(self) -> np.random.SeedSequence:
        return np.random.SeedSequence(self.base_seed, spawn_key=(
            zlib.crc32(self.method.encode()), zlib.crc32(self.instance.encode()), self.run))


def execute(task: Task) -> Dict:
    t0 = time.perf_counter()
    problem = make_problem(task.instance, distance=task.distance)
    result = DiscreteVOA(task.method, VOAConfig()).run(problem, task.max_fes,
                                                       np.random.default_rng(task.seed_sequence()))
    row = {"task": asdict(task), "key": task.key, "seconds": time.perf_counter() - t0}
    row.update(result.to_dict())
    return row


def build_tasks(methods, instances, runs, max_fes, distance, seed) -> List[Task]:
    return [Task(m, i, r, max_fes, distance, seed) for m in methods for i in instances for r in range(runs)]


def load_runs(path: Path) -> List[Dict]:
    """Rows of runs.jsonl. A truncated last line (process killed while writing) is ignored."""
    if not path.exists():
        return []
    rows = []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    for k, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if k != len(lines) - 1:
                raise
            print(f"warning: ignoring a truncated last line in {path}", file=sys.stderr)
    return rows


def write_metadata(out: Path, args: argparse.Namespace) -> None:
    """Appends one record per invocation to metadata.json (several commands may write into the
    same output folder)."""
    path = out / "metadata.json"
    history = json.loads(path.read_text()) if path.exists() else []
    history.append({
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dvoa_version": __version__, "python": sys.version, "numpy": np.__version__,
        "platform": platform.platform(), "machine": platform.machine(),
        "command": " ".join(sys.argv), "arguments": {k: v for k, v in vars(args).items() if k != "func"},
        "voa_config": asdict(VOAConfig()),
    })
    path.write_text(json.dumps(history, indent=2, default=str))


def _split(value: str) -> List[str]:
    return [v for v in value.split(",") if v]


def cmd_run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    methods = _split(args.methods)
    for m in methods:
        if m not in ENCODINGS:
            raise SystemExit(f"unknown method {m!r}; choose from {sorted(ENCODINGS)}")
    instances = _split(args.instances) if args.instances else candidate_instances(_split(args.problems))
    for i in instances:
        if i not in INSTANCES:
            raise SystemExit(f"unknown instance {i!r}")
    tasks = build_tasks(methods, instances, args.runs, args.max_fes, args.distance, args.seed)
    runs_path = out / "runs.jsonl"
    done = {r["key"] for r in load_runs(runs_path)}
    todo = [t for t in tasks if t.key not in done]
    # Heaviest first (transformation function on large instances) for better load balancing.
    todo.sort(key=lambda t: -(make_problem_size(t.instance) ** (2 if t.method == "tf" else 1)))
    write_metadata(out, args)
    print(f"{len(todo)} runs to execute ({len(tasks) - len(todo)} already done) -> {runs_path}", flush=True)
    t0 = time.time()
    failed = 0
    with runs_path.open("a") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, t): t for t in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:  # keep the other runs; record the failure
                failed += 1
                with (out / "errors.jsonl").open("a") as eh:
                    eh.write(json.dumps({"task": asdict(futures[fut]), "error": repr(exc)}) + "\n")
                continue
            row["dvoa_version"] = __version__
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if k % max(1, len(todo) // 20) == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} done, {time.time() - t0:.0f}s elapsed", flush=True)
    if failed:
        raise SystemExit(f"{failed} run(s) failed; see {out / 'errors.jsonl'}")


_SIZES: Dict[str, int] = {}


def make_problem_size(instance: str) -> int:
    if instance not in _SIZES:
        _SIZES[instance] = make_problem(instance).n
    return _SIZES[instance]


def cmd_report(args: argparse.Namespace) -> None:
    from .report import write_report
    out = Path(args.out)
    print(f"wrote {write_report(load_runs(out / 'runs.jsonl'), out)}")


def cmd_audit(args: argparse.Namespace) -> None:
    from .audit import audit_markdown
    print("\n".join(audit_markdown()))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="dvoa-experiment", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run experiments (resumable)")
    r.add_argument("--out", required=True)
    r.add_argument("--methods", default=",".join(DISSERTATION_METHODS),
                   help=f"comma-separated; available: {','.join(ENCODINGS)}")
    r.add_argument("--problems", default="tsp,cvrp,qap,gap",
                   help="problems whose candidate instances are run (ignored with --instances)")
    r.add_argument("--instances", default="", help="comma-separated instance keys (overrides --problems)")
    r.add_argument("--runs", type=int, default=RUNS)
    r.add_argument("--max-fes", type=int, default=DEFAULT_MAX_FES)
    r.add_argument("--distance", choices=DISTANCES, default="real")
    r.add_argument("--seed", type=int, default=DEFAULT_SEED)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.set_defaults(func=cmd_run)
    rep = sub.add_parser("report", help="summarise runs.jsonl into REPORT.md / summary.csv")
    rep.add_argument("--out", required=True)
    rep.set_defaults(func=cmd_report)
    au = sub.add_parser("audit", help="consistency checks of the published Tables 6.1-6.5")
    au.set_defaults(func=cmd_audit)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
