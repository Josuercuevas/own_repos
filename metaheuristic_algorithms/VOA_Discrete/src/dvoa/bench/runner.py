"""Experiment tasks: one task = one run of one algorithm (with fixed parameters) on one instance.

Reproducibility: the random generator of a run is seeded with
``SeedSequence(base_seed, spawn_key=(crc32(algorithm), crc32(kind:instance), run))``, so a
run's result does not depend on which other runs are executed, in which order, or on how many
worker processes are used. Results are appended to ``runs.jsonl``; an interrupted experiment
resumes where it stopped (tasks already in the file are skipped).
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .. import __version__
from ..algorithms import make
from ..problems import load

DEFAULT_SEED = 20261222


@dataclass(frozen=True)
class Task:
    algorithm: str
    kind: str
    instance: str
    run: int
    max_evals: int
    params: str = "{}"          # JSON with sorted keys (hashable, part of the task key)
    base_seed: int = DEFAULT_SEED

    @property
    def key(self) -> str:
        return (f"{self.algorithm}|{self.kind}:{self.instance}|{self.run}|{self.max_evals}|"
                f"{self.base_seed}|{self.params}")

    def seed_sequence(self) -> np.random.SeedSequence:
        return np.random.SeedSequence(self.base_seed, spawn_key=(
            zlib.crc32(self.algorithm.encode()), zlib.crc32(f"{self.kind}:{self.instance}".encode()),
            self.run))


def params_json(params: Optional[Dict]) -> str:
    return json.dumps(params or {}, sort_keys=True)


def _downsample(rows: List, k: int = 200) -> List:
    if len(rows) <= k:
        return rows
    idx = np.unique(np.r_[np.linspace(0, len(rows) - 1, k).astype(int), len(rows) - 1])
    return [rows[i] for i in idx]


def execute(task: Task) -> Dict:
    problem = load(task.kind, task.instance)
    algo = make(task.algorithm, json.loads(task.params))
    result = algo.run(problem, task.max_evals, np.random.default_rng(task.seed_sequence()))
    row = {"key": task.key, "task": asdict(task), "dvoa_version": __version__}
    row.update(result.to_dict())
    row["trace"] = _downsample(row["trace"])
    return row


def load_runs(path: Path) -> List[Dict]:
    """Rows of a runs.jsonl file; a truncated last line (killed while writing) is ignored."""
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    rows = []
    for k, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if k != len(lines) - 1:
                raise
            print(f"warning: ignoring a truncated last line in {path}", file=sys.stderr)
    return rows


def environment() -> Dict:
    import numba
    import scipy
    return {"dvoa_version": __version__, "python": sys.version.split()[0], "numpy": np.__version__,
            "numba": numba.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
            "machine": platform.machine()}


def write_metadata(out: Path, record: Dict) -> None:
    path = out / "metadata.json"
    history = json.loads(path.read_text()) if path.exists() else []
    history.append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "command": " ".join(sys.argv),
                    **environment(), **record})
    path.write_text(json.dumps(history, indent=2, default=str))


def run_tasks(tasks: Iterable[Task], out: Path, workers: int, record: Optional[Dict] = None,
              quiet: bool = False) -> List[Dict]:
    """Execute the tasks not yet in ``out/runs.jsonl``; returns all rows of the requested tasks."""
    out.mkdir(parents=True, exist_ok=True)
    tasks = list(tasks)
    runs_path = out / "runs.jsonl"
    done = {r["key"] for r in load_runs(runs_path)}
    todo = [t for t in tasks if t.key not in done]
    sizes: Dict = {}

    def weight(t: Task) -> float:
        k = (t.kind, t.instance)
        if k not in sizes:
            sizes[k] = load(*k).size
        return -sizes[k] * t.max_evals

    todo.sort(key=weight)  # longest first, for load balancing
    write_metadata(out, {"tasks": len(tasks), "to_run": len(todo), **(record or {})})
    if not quiet:
        print(f"{len(todo)} runs to execute ({len(tasks) - len(todo)} already done) -> {runs_path}", flush=True)
    t0, failed = time.time(), 0
    # At most a few tasks per worker are in flight: submitting tens of thousands of tasks at once
    # can deadlock ProcessPoolExecutor on Python < 3.12 (CPython gh-105829, full wake-up pipe).
    window = max(1, 4 * workers)
    pending = iter(todo)
    with runs_path.open("a") as fh, ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for t in itertools.islice(pending, window):
            futures[pool.submit(execute, t)] = t
        k = 0
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in finished:
                task = futures.pop(fut)
                k += 1
                nxt = next(pending, None)
                if nxt is not None:
                    futures[pool.submit(execute, nxt)] = nxt
                try:
                    row = fut.result()
                except Exception as exc:  # keep the other runs; record the failure
                    failed += 1
                    with (out / "errors.jsonl").open("a") as eh:
                        eh.write(json.dumps({"task": asdict(task), "error": repr(exc)}) + "\n")
                    continue
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if not quiet and (k % max(1, len(todo) // 20) == 0 or k == len(todo)):
                    print(f"  {k}/{len(todo)} done, {time.time() - t0:.0f}s elapsed", flush=True)
    if failed:
        raise RuntimeError(f"{failed} run(s) failed; see {out / 'errors.jsonl'}")
    wanted = {t.key for t in tasks}
    return [r for r in load_runs(runs_path) if r["key"] in wanted]
