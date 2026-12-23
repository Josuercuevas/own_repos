"""Experiments for the GPU-VOA study: the dissertation protocol on the GPU, the CPU reference, and
the speed-scaling study.

Output layout (one folder per study, e.g. ``results/paper``)::

    results/paper/
      reference/          runs.jsonl  metadata.json   original VOA (NumPy, one run/process; not SaVOA)
      voa-cuda-float64/   runs.jsonl  metadata.json   batched VOA on the GPU, float64
      voa-cuda-float32/   ...                         same, float32 (speed mode)
      voa-cpu-float64/    ...                         batched VOA on the CPU (no GPU): isolates the
                                                      gain of the restructuring from the hardware
      scaling/            scaling.jsonl scaling.csv   time vs. dimension and number of concurrent runs
      REPORT.md  summary.csv                          written by ``voa-gpu report``

Every ``runs.jsonl`` uses the record format of ``savoa-experiment`` (same keys), so every result
set can be read by the same report code. Runs are appended as they finish and re-running a command
skips completed runs (resumable).
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

from . import __version__
from .benchmarks import FUNCTION_ORDER, get_benchmark
from .device import Timer, environment_info, resolve_device, resolve_dtype
from .voa import BatchedVOA, BatchProblem, VOAConfig, suggest_batch_runs

DEFAULT_SEED = 20261221  # same base seed as savoa-experiment
RUNS = 30
MAX_FES = {30: 1_000_000, 100: 2_000_000, 1000: 5_000_000}


def _savoa():
    """The CPU reference package (``../VOA_SelfAdaptive``). Needed for the DoE settings of every
    function, the shifted instances and the reference runs."""
    try:
        import savoa  # noqa: F401
        import savoa.experiments
        import savoa.reference
    except ImportError as exc:  # pragma: no cover - environment problem
        raise SystemExit("The package holding the original VOA (`savoa`, ../VOA_SelfAdaptive) is not installed. Run scripts/setup_env.sh, "
                         "or: pip install -e ../VOA_SelfAdaptive") from exc
    return savoa


def voa_config(function: str, dim: int) -> VOAConfig:
    """The DoE settings of Tables 5.2/5.5/5.10, exactly as the reference harness uses them."""
    settings = _savoa().reference.VOA_SETTINGS.get(dim, {}).get(function)
    if settings is None:
        return VOAConfig()
    s, gs, gc = settings
    return VOAConfig(n_strong=s, growth_rate_strong=gs, growth_rate_common=gc)


def default_max_fes(dim: int) -> int:
    return MAX_FES.get(dim, 10_000 * dim)


def shift_vector(function: str, dim: int, run: int, base_seed: int) -> np.ndarray:
    """The location shift of run ``run``: identical to the reference harness, so the GPU and the
    CPU reference solve exactly the same shifted instances."""
    sx = _savoa().experiments
    task = sx.Task("voa", function, dim, run, default_max_fes(dim), True, base_seed)
    return task.shift_vector()


def _crc(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


@dataclass(frozen=True)
class Batch:
    label: str
    function: str
    dim: int
    runs: tuple  # run indices
    max_fes: int
    shifted: bool
    base_seed: int

    def key(self, run: int) -> str:
        return f"{self.label}|{self.function}|{self.dim}|{run}|{self.max_fes}|{int(self.shifted)}"

    def seed(self) -> int:
        ss = np.random.SeedSequence(entropy=self.base_seed, spawn_key=(
            _crc(self.label), _crc(self.function), self.dim, self.runs[0], len(self.runs), int(self.shifted)))
        return int(ss.generate_state(1, np.uint64)[0] >> np.uint64(1))  # fits a signed 64-bit seed


def build_batches(label: str, functions: Iterable[str], dims: Iterable[int], runs: int, batch_runs: int,
                  max_fes: Optional[int], shifted: bool, base_seed: int) -> List[Batch]:
    if shifted:
        functions = [f for f in functions if get_benchmark(f).shift_safe]
    out = []
    for d in dims:
        for f in functions:
            for a in range(0, runs, batch_runs):
                out.append(Batch(label, f, d, tuple(range(a, min(runs, a + batch_runs))),
                                 max_fes or default_max_fes(d), shifted, base_seed))
    return out


def load_runs(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_metadata(folder: Path, extra: Dict) -> None:
    meta = {"voa_gpu_version": __version__, "command": " ".join(sys.argv),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))


def warm_up(device: torch.device, dtype: torch.dtype, dim: int) -> None:
    """First CUDA calls pay for context creation and kernel loading: keep that out of the timings."""
    BatchedVOA().run(BatchProblem(get_benchmark("sphere"), dim, 5_000, 2), 0, device, dtype)


def execute_batch(batch: Batch, device: torch.device, dtype: torch.dtype, width_multiple: int = 1) -> List[Dict]:
    bench = get_benchmark(batch.function)
    shifts = (np.stack([shift_vector(batch.function, batch.dim, r, batch.base_seed) for r in batch.runs])
              if batch.shifted else None)
    problem = BatchProblem(bench, batch.dim, batch.max_fes, len(batch.runs), shifts=shifts)
    algo = BatchedVOA(voa_config(batch.function, batch.dim), width_multiple=width_multiple)
    res = algo.run(problem, batch.seed(), device, dtype)
    records = []
    for r, rr in zip(batch.runs, res.runs):
        records.append({
            "key": batch.key(r), "algorithm": batch.label, "function": batch.function, "dim": batch.dim,
            "run": r, "max_fes": batch.max_fes, "shifted": batch.shifted, "base_seed": batch.base_seed,
            "best_error": rr.best_error, "best_f": rr.best_f, "f_opt": problem.f_opt, "fes": rr.fes,
            "iterations": rr.iterations,
            # time per run = batch wall time shared by its runs (they run concurrently)
            "seconds": res.seconds / len(batch.runs), "batch_seconds": res.seconds,
            "batch_size": len(batch.runs), "batch_seed": batch.seed(), "device": res.device,
            "dtype": res.dtype, "trace": rr.trace, "diagnostics": rr.diagnostics,
        })
    return records


def _worker_init(threads: int) -> None:
    torch.set_num_threads(threads)


def _execute_safe(batch: Batch, device: str, dtype: str, width_multiple: int):
    """Runs one batch; returns (batch, records, error). Picklable entry point for worker processes."""
    dev = resolve_device(device)
    try:
        return batch, execute_batch(batch, dev, resolve_dtype(dtype, dev), width_multiple), None
    except FloatingPointError as exc:  # NaN / -inf from the objective: record it, go on
        return batch, [], str(exc)


def run_gpu(out: Path, functions: Sequence[str], dims: Sequence[int], runs: int, max_fes: Optional[int],
            shifted: bool, base_seed: int, device: str, dtype: str, batch_runs: int,
            width_multiple: int = 1, label: Optional[str] = None, workers: int = 1) -> Path:
    """``workers > 1`` (CPU only) executes batches in that many processes with one thread each:
    the way to use a multi-core CPU without a GPU. On a GPU keep ``workers = 1``."""
    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    if workers > 1 and dev.type != "cpu":
        raise ValueError("--workers > 1 is only for --device cpu")
    label = label or f"voa-{dev.type}-{dtype}"
    folder = out / label
    folder.mkdir(parents=True, exist_ok=True)
    runs_file = folder / "runs.jsonl"
    done = {r["key"] for r in load_runs(runs_file)}
    _write_metadata(folder, {"environment": environment_info(dev), "label": label, "dtype": dtype,
                             "batch_runs": batch_runs, "width_multiple": width_multiple, "workers": workers})
    pending = []
    for d in dims:
        br = suggest_batch_runs(VOAConfig(max_population=1000, growth_rate_strong=8, growth_rate_common=8),
                                d, dt, dev, batch_runs)
        if br < batch_runs:
            print(f"  {d}D: batch reduced from {batch_runs} to {br} concurrent runs to fit device memory")
        pending += [b for b in build_batches(label, functions, [d], runs, br, max_fes, shifted, base_seed)
                    if any(b.key(r) not in done for r in b.runs)]
    n_runs = sum(len(b.runs) for b in pending)
    print(f"[{label}] {len(pending)} batches / {n_runs} runs to execute -> {runs_file}", flush=True)
    if not pending:
        return runs_file
    t0 = time.time()

    def results():
        if workers <= 1:
            warm_up(dev, dt, min(dims))
            for b in pending:
                yield _execute_safe(b, str(dev), dtype, width_multiple)
            return
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                                 initargs=(1,)) as pool:
            futures = [pool.submit(_execute_safe, b, str(dev), dtype, width_multiple) for b in pending]
            for fut in as_completed(futures):
                yield fut.result()

    with runs_file.open("a") as fh:
        for i, (b, recs, error) in enumerate(results(), 1):
            if error is not None:
                with (folder / "failures.jsonl").open("a") as ff:
                    ff.write(json.dumps({"function": b.function, "dim": b.dim, "runs": list(b.runs),
                                         "dtype": dtype, "error": error}) + "\n")
                print(f"  [{i}/{len(pending)}] {b.function} {b.dim}D: FAILED ({error}); see failures.jsonl",
                      flush=True)
                continue
            recs = [r for r in recs if r["key"] not in done]
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            med = float(np.median([r["best_error"] for r in recs])) if recs else float("nan")
            print(f"  [{i}/{len(pending)}] {b.function:17s} {b.dim:5d}D runs {b.runs[0]}-{b.runs[-1]}: "
                  f"{recs[0]['batch_seconds'] if recs else 0:8.2f}s  median error {med:.3e}  "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)
    return runs_file


def run_reference(out: Path, functions: Sequence[str], dims: Sequence[int], runs: int,
                  max_fes: Optional[int], shifted: bool, base_seed: int, workers: int) -> Path:
    """The original continuous VOA (class ``VOA`` of ``VOA_SelfAdaptive/src/savoa/voa.py``; not SaVOA)
    on the same protocol, through the harness of that package with ``--algorithms voa``."""
    sx = _savoa().experiments
    folder = out / "reference"
    argv = ["run", "--out", str(folder), "--algorithms", "voa", "--dims", ",".join(map(str, dims)),
            "--functions", ",".join(functions), "--runs", str(runs), "--seed", str(base_seed),
            "--workers", str(workers)]
    if max_fes:
        argv += ["--max-fes", str(max_fes)]
    if shifted:
        argv.append("--shifted")
    sx.main(argv)
    return folder / "runs.jsonl"


def run_scaling(out: Path, functions: Sequence[str], dims: Sequence[int], batch_sizes: Sequence[int],
                max_fes: int, devices: Sequence[str], dtypes: Sequence[str], reference_runs: int,
                base_seed: int, width_multiple: int = 1) -> Path:
    """Wall-clock time per run vs. dimension and number of concurrent runs, against the CPU
    original VOA (class ``VOA``, NumPy; not SaVOA; one run at a time, one process). Speed-up = reference seconds per run
    / batched seconds per run. ``reference_runs = 0`` skips the reference."""
    sv = _savoa()
    folder = out / "scaling"
    folder.mkdir(parents=True, exist_ok=True)
    jsonl = folder / "scaling.jsonl"
    _write_metadata(folder, {"environment": environment_info(resolve_device(devices[0]))})
    rows = []
    with jsonl.open("a") as fh:
        for f in functions:
            for d in dims:
                cfg = voa_config(f, d)
                ref_s = float("nan")
                if reference_runs > 0:
                    algo = sv.VOA(sv.VOAConfig(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__}))
                    times = []
                    for r in range(reference_runs):
                        p = sv.Problem(sv.get_benchmark(f), d, max_fes)
                        t = time.perf_counter()
                        algo.run(p, np.random.default_rng(base_seed + r))
                        times.append(time.perf_counter() - t)
                    ref_s = float(np.mean(times))
                    print(f"  {f:17s} {d:5d}D original VOA (numpy)   {ref_s:8.3f} s/run", flush=True)
                for dev_name in devices:
                    dev = resolve_device(dev_name)
                    for dtype in dtypes:
                        try:
                            dt = resolve_dtype(dtype, dev)
                        except ValueError as exc:
                            print(f"  skip {dev}/{dtype}: {exc}")
                            continue
                        warm_up(dev, dt, d)
                        for R in batch_sizes:
                            if suggest_batch_runs(cfg, d, dt, dev, R) < R:
                                print(f"  skip {dev}/{dtype} R={R} at {d}D: does not fit in device memory")
                                continue
                            algo = BatchedVOA(cfg, width_multiple=width_multiple)
                            res = algo.run(BatchProblem(get_benchmark(f), d, max_fes, R), base_seed, dev, dt)
                            per_run = res.seconds / R
                            row = {"function": f, "dim": d, "max_fes": max_fes, "device": str(dev),
                                   "device_name": environment_info(dev).get("cuda_device", str(dev)),
                                   "dtype": dtype, "concurrent_runs": R, "batch_seconds": res.seconds,
                                   "seconds_per_run": per_run, "fes_per_second": R * max_fes / res.seconds,
                                   "reference_seconds_per_run": ref_s, "speedup": ref_s / per_run,
                                   "median_error": float(np.median(res.best_errors))}
                            rows.append(row)
                            fh.write(json.dumps(row) + "\n")
                            fh.flush()
                            print(f"  {f:17s} {d:5d}D {str(dev):6s} {dtype} R={R:4d}: {per_run:8.4f} s/run, "
                                  f"{row['fes_per_second']:.3e} FE/s, speed-up x{row['speedup']:.1f}", flush=True)
    _write_csv(folder / "scaling.csv", load_runs(jsonl))
    return jsonl


def _write_csv(path: Path, rows: List[Dict]) -> None:
    import csv

    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)
