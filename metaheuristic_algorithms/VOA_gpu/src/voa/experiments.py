"""Experiments of the study: every batched algorithm against its reference on the dissertation
protocol, and the speed studies.

Six algorithms, each with a reference and a batched implementation (``algorithm`` = voa, ipop, ga,
pso, de or abc):

* **VOA**: the original continuous Virus Optimization Algorithm, NumPy, CPU, one run per process
  (``voa.cpu.VOA``). The baseline.
* **VOA-GPU**: the same algorithm, batched (many runs at once) on a PyTorch device
  (``voa.gpu.VOAGPU``). Result sets are named ``VOA-GPU-<device>-<dtype>``.
* **IPOP-CMA-ES** (``voa.ipop``) and **IPOP-CMA-ES-GPU** (``voa.ipop_gpu``): the second algorithm,
  whose population also changes size during a run (at its restarts). It is run with the same
  protocol, budgets and instances; select it with ``algorithm="ipop"``.
* **GA, PSO, DE, ABC** (``voa.baselines``) and their batched versions (``voa.baselines_gpu``): the
  fixed-population algorithms of the speed comparison; result sets ``GA``, ``GA-GPU-<device>-<dtype>``...

Output layout (one folder per study, ``results/study``)::

    results/study/
      VOA/                    runs.jsonl metadata.json   VOA (original), CPU
      VOA-GPU-cuda-float64/   runs.jsonl metadata.json   VOA-GPU on the GPU, float64
      VOA-GPU-cuda-float32/   ...                        VOA-GPU on the GPU, float32 (speed mode)
      VOA-GPU-cpu-float64/    ...                        VOA-GPU code on the CPU (optional stage ``cpu``;
                                                         not part of the paper's run)
      IPOP-CMA-ES/ IPOP-CMA-ES-GPU-cuda-float64/         IPOP-CMA-ES and its batched version
      GA/ GA-GPU-<device>-float64/ ... ABC/ ...          the fixed-population baselines
      scaling/ scaling-ipop/  scaling.jsonl scaling.csv  time vs. dimension and concurrent runs
      speed/scaling*/                                    the six-algorithm speed comparison
      profile/eigh.jsonl                                 batched eigendecomposition timings
      figures/  REPORT.md  summary.csv speed_summary.csv written by ``voa-gpu report`` / ``figures``

Records are appended as runs finish; re-running a command skips completed runs (resumable).
Seeds: every VOA run has its own seed from (base seed, function, dimension, run, shifted); every
VOA-GPU batch has one from (base seed, function, dimension, first run, batch size, shifted). Shifted
instances depend only on (base seed, function, dimension, run), so VOA and VOA-GPU solve the same
shifted instances. The other algorithms are seeded the same way, with the algorithm in the key, and
see the same shifted instances.
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

from . import __version__
from .benchmarks import get_benchmark, random_shift
from .config import MAX_FES, VOAConfig
from .cpu import VOA, Problem
from .device import environment_info, resolve_device, resolve_dtype
from .gpu import VOAGPU, BatchProblem, suggest_batch_runs
from .result import RunResult

VOA_NAME = "VOA"
GPU_NAME = "VOA-GPU"
IPOP_NAME = "IPOP-CMA-ES"
IPOP_GPU_NAME = "IPOP-CMA-ES-GPU"
DEFAULT_SEED = 20261221
# Seed tags: fixed strings, so that renaming a result set never changes its random numbers.
_VOA_SEED_TAG = "voa"
_GPU_SEED_TAG = "VOA-GPU"
#: fixed-population speed baselines (voa.baselines): GA, PSO, DE, ABC and their batched versions
BASELINE_NAMES = ("GA", "PSO", "DE", "ABC")
_SEED_TAGS = {VOA_NAME: _VOA_SEED_TAG, GPU_NAME: _GPU_SEED_TAG, IPOP_NAME: "ipop", IPOP_GPU_NAME: "IPOP-CMA-ES-GPU",
              **{b: b.lower() for b in BASELINE_NAMES}, **{f"{b}-GPU": f"{b}-GPU" for b in BASELINE_NAMES}}
#: algorithm option -> (reference name, batched name)
ALGORITHMS = {"voa": (VOA_NAME, GPU_NAME), "ipop": (IPOP_NAME, IPOP_GPU_NAME),
              **{b.lower(): (b, f"{b}-GPU") for b in BASELINE_NAMES}}


def default_max_fes(dim: int) -> int:
    """FE budget of the dissertation for dimension ``dim`` (10,000·dim when not tabulated)."""
    return MAX_FES.get(dim, 10_000 * dim)


def _crc(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def shift_vector(function: str, dim: int, run: int, base_seed: int) -> np.ndarray:
    """Location shift of run ``run``: the same instance for VOA and VOA-GPU."""
    ss = np.random.SeedSequence(entropy=base_seed, spawn_key=(_crc("shift"), _crc(function), dim, run))
    return random_shift(get_benchmark(function), dim, np.random.default_rng(ss))


def load_runs(path: Path) -> List[Dict]:
    """The run records of one ``runs.jsonl`` (empty if the file does not exist)."""
    if not path.exists():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_metadata(folder: Path, extra: Dict) -> None:
    # the program name without its directory, so that no local path (user name) is recorded
    command = " ".join([Path(sys.argv[0]).name] + sys.argv[1:]) if sys.argv else ""
    meta = {"voa_gpu_version": __version__, "command": command,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))


def _diagnostics(res: RunResult, algorithm: str = VOA_NAME) -> Dict:
    if algorithm in (IPOP_NAME, IPOP_GPU_NAME):
        return {"config": res.config, "final_population": res.final_population,
                "restarts": res.history[-1][2] if res.history else 0,
                "history(fes,lambda,restarts)": [list(h) for h in res.history]}
    return {"config": res.config, "final_population": res.final_population,
            "history(fes,pop,intensity)": [list(h) for h in res.history]}


def _functions(functions: Iterable[str], shifted: bool) -> List[str]:
    # functions whose optimum is not the minimum over R^n cannot be shifted (Schwefel 2.26)
    return [f for f in functions if not shifted or get_benchmark(f).shift_safe]


# ----------------------------------------------------------------------------------------------
# VOA (original, NumPy, CPU)
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class VoaTask:
    """One run of a reference algorithm (VOA or IPOP-CMA-ES), executed in its own process."""
    function: str
    dim: int
    run: int
    max_fes: int
    shifted: bool
    base_seed: int
    algorithm: str = VOA_NAME  # VOA_NAME or IPOP_NAME

    @property
    def key(self) -> str:
        return f"{self.algorithm}|{self.function}|{self.dim}|{self.run}|{self.max_fes}|{int(self.shifted)}"

    def seed_sequence(self) -> np.random.SeedSequence:
        """Seed of this run, derived from the base seed, algorithm, function, dimension, run and shift."""
        return np.random.SeedSequence(entropy=self.base_seed, spawn_key=(
            _crc(_SEED_TAGS[self.algorithm]), _crc(self.function), self.dim, self.run, int(self.shifted)))


def _reference_algorithm(algorithm: str, function: str, dim: int):
    if algorithm == IPOP_NAME:
        from .ipop import IPOPCMAES
        return IPOPCMAES()
    if algorithm in BASELINE_NAMES:
        from .baselines import BASELINES
        return BASELINES[algorithm]()
    return VOA(VOAConfig.for_problem(function, dim))


def execute_voa(task: VoaTask) -> Dict:
    """Execute one reference run and return its JSON record."""
    shift = shift_vector(task.function, task.dim, task.run, task.base_seed) if task.shifted else None
    problem = Problem(get_benchmark(task.function), task.dim, task.max_fes, shift=shift)
    algo = _reference_algorithm(task.algorithm, task.function, task.dim)
    t0 = time.perf_counter()
    res = algo.run(problem, np.random.default_rng(task.seed_sequence()))
    elapsed = time.perf_counter() - t0
    return {
        "key": task.key, "algorithm": task.algorithm, "function": task.function, "dim": task.dim, "run": task.run,
        "max_fes": task.max_fes, "shifted": task.shifted, "base_seed": task.base_seed,
        "best_error": res.best_error, "best_f": res.best_f, "f_opt": problem.f_opt, "fes": res.fes,
        "iterations": res.iterations, "seconds": elapsed, "device": "cpu (numpy)", "dtype": "float64",
        "trace": res.trace, "diagnostics": _diagnostics(res, task.algorithm),
    }


def run_voa(out: Path, functions: Sequence[str], dims: Sequence[int], runs: int, max_fes: Optional[int],
            shifted: bool, base_seed: int, workers: int, algorithm: str = "voa") -> Path:
    """The reference implementation of ``algorithm`` (voa, ipop, ga, pso, de or abc: VOA,
    IPOP-CMA-ES or a fixed-population baseline), one run per process, ``workers`` processes
    (single-threaded NumPy)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    name = ALGORITHMS[algorithm][0]
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    runs_file = folder / "runs.jsonl"
    done = {r["key"] for r in load_runs(runs_file)}
    tasks = [VoaTask(f, d, r, max_fes or default_max_fes(d), shifted, base_seed, name)
             for d in dims for f in _functions(functions, shifted) for r in range(runs)]
    tasks = [t for t in tasks if t.key not in done]
    _write_metadata(folder, {"algorithm": name, "environment": environment_info(), "workers": workers})
    print(f"[{name}] {len(tasks)} runs to execute ({len(done)} already done) -> {runs_file}", flush=True)
    if not tasks:
        return runs_file
    t0 = time.time()
    with runs_file.open("a") as fh, ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute_voa, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done, {time.time() - t0:.0f}s elapsed", flush=True)
    return runs_file


# ----------------------------------------------------------------------------------------------
# VOA-GPU (batched, any PyTorch device)
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Batch:
    """A group of runs of one case executed together by a batched algorithm (VOA-GPU or IPOP-CMA-ES-GPU)."""
    label: str
    function: str
    dim: int
    runs: tuple  # run indices
    max_fes: int
    shifted: bool
    base_seed: int
    algorithm: str = GPU_NAME  # GPU_NAME or IPOP_GPU_NAME

    def key(self, run: int) -> str:
        """Record key of run ``run``; a key already in ``runs.jsonl`` is never executed again."""
        return f"{self.label}|{self.function}|{self.dim}|{run}|{self.max_fes}|{int(self.shifted)}"

    def seed(self) -> int:
        """Device seed of the batch, derived like the reference seeds (different streams, same derivation)."""
        ss = np.random.SeedSequence(entropy=self.base_seed, spawn_key=(
            _crc(_SEED_TAGS[self.algorithm]), _crc(self.function), self.dim, self.runs[0], len(self.runs), int(self.shifted)))
        return int(ss.generate_state(1, np.uint64)[0] >> np.uint64(1))  # fits a signed 64-bit seed


def build_batches(label: str, functions: Iterable[str], dims: Iterable[int], runs: int, batch_runs: int,
                  max_fes: Optional[int], shifted: bool, base_seed: int,
                  algorithm: str = GPU_NAME) -> List[Batch]:
    """Split the runs of every (function, dim) case into batches of at most ``batch_runs`` runs."""
    return [Batch(label, f, d, tuple(range(a, min(runs, a + batch_runs))), max_fes or default_max_fes(d),
                  shifted, base_seed, algorithm)
            for d in dims for f in _functions(functions, shifted) for a in range(0, runs, batch_runs)]


def _batched_algorithm(algorithm: str, function: str, dim: int, device, dtype, width_multiple: int = 1):
    if algorithm == IPOP_GPU_NAME:
        from .ipop_gpu import IPOPGPU
        return IPOPGPU(device=device, dtype=dtype)
    if algorithm.endswith("-GPU") and algorithm[:-4] in BASELINE_NAMES:
        from .baselines_gpu import BATCHED_BASELINES
        return BATCHED_BASELINES[algorithm[:-4]](device=device, dtype=dtype)
    return VOAGPU(VOAConfig.for_problem(function, dim), device, dtype, width_multiple)


def warm_up(device: torch.device, dtype: torch.dtype, dim: int, algorithm: str = GPU_NAME) -> None:
    """First CUDA calls pay for context creation and kernel loading: keep that out of the timings."""
    _batched_algorithm(algorithm, "sphere", dim, device, dtype).run(BatchProblem(get_benchmark("sphere"), dim, 5_000, 2), 0)


def execute_batch(batch: Batch, device: torch.device, dtype: torch.dtype, width_multiple: int = 1) -> List[Dict]:
    """Execute one batch on ``device`` and return one JSON record per run."""
    shifts = (np.stack([shift_vector(batch.function, batch.dim, r, batch.base_seed) for r in batch.runs])
              if batch.shifted else None)
    problem = BatchProblem(get_benchmark(batch.function), batch.dim, batch.max_fes, len(batch.runs), shifts=shifts)
    algo = _batched_algorithm(batch.algorithm, batch.function, batch.dim, device, dtype, width_multiple)
    res = algo.run(problem, batch.seed())
    fill = getattr(algo, "last_fill", None)
    return [{
        "key": batch.key(r), "algorithm": batch.label, "function": batch.function, "dim": batch.dim,
        "run": r, "max_fes": batch.max_fes, "shifted": batch.shifted, "base_seed": batch.base_seed,
        "best_error": rr.best_error, "best_f": rr.best_f, "f_opt": problem.f_opt, "fes": rr.fes,
        "iterations": rr.iterations,
        # time per run = batch wall time shared by its runs (they run concurrently)
        "seconds": res.seconds / len(batch.runs), "batch_seconds": res.seconds,
        "batch_size": len(batch.runs), "batch_seed": batch.seed(), "device": res.device,
        "dtype": res.dtype, "peak_memory_gb": _gb(res.peak_memory_bytes),
        **({} if fill is None else {"batch_fill": fill}),
        "trace": rr.trace, "diagnostics": _diagnostics(rr, batch.algorithm),
    } for r, rr in zip(batch.runs, res.runs)]


OUT_OF_MEMORY = "out of device memory"


def _gb(n: Optional[int]) -> Optional[float]:
    return None if n is None else round(n / 2**30, 3)


def _free_device_memory(dev: torch.device) -> None:
    import gc

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _worker_init(threads: int) -> None:
    torch.set_num_threads(threads)


def _execute_safe(batch: Batch, device: str, dtype: str, width_multiple: int):
    """Runs one batch; returns (batch, records, error). Picklable entry point for worker processes."""
    dev = resolve_device(device)
    try:
        return batch, execute_batch(batch, dev, resolve_dtype(dtype, dev), width_multiple), None
    except FloatingPointError as exc:  # NaN / -inf from the objective: record it, go on
        return batch, [], str(exc)
    except torch.cuda.OutOfMemoryError:
        _free_device_memory(dev)
        return batch, [], OUT_OF_MEMORY


def run_gpu(out: Path, functions: Sequence[str], dims: Sequence[int], runs: int, max_fes: Optional[int],
            shifted: bool, base_seed: int, device: str, dtype: str, batch_runs: int,
            width_multiple: int = 1, label: Optional[str] = None, workers: int = 1,
            algorithm: str = "voa") -> Path:
    """The batched version of ``algorithm`` (VOA-GPU, IPOP-CMA-ES-GPU, GA-GPU, PSO-GPU, DE-GPU or
    ABC-GPU) on ``device``, in batches of ``batch_runs`` runs. ``workers > 1`` (CPU only) executes
    batches in that many processes with one thread each: the way to use a multi-core CPU without a
    GPU. On a GPU keep ``workers = 1``."""
    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    if workers > 1 and dev.type != "cpu":
        raise ValueError("--workers > 1 is only for --device cpu")
    name = ALGORITHMS[algorithm][1]
    label = label or f"{name}-{dev.type}-{dtype}"
    folder = out / label
    folder.mkdir(parents=True, exist_ok=True)
    runs_file = folder / "runs.jsonl"
    done = {r["key"] for r in load_runs(runs_file)}
    _write_metadata(folder, {"algorithm": name, "environment": environment_info(dev), "label": label,
                             "dtype": dtype, "batch_runs": batch_runs, "width_multiple": width_multiple,
                             "workers": workers})
    pending = []
    for d in dims:
        br = (batch_runs if name != GPU_NAME else
              suggest_batch_runs(VOAConfig(max_population=1000, growth_rate_strong=8, growth_rate_common=8),
                                 d, dt, dev, batch_runs))
        if br < batch_runs:
            print(f"  {d}D: batch reduced from {batch_runs} to {br} concurrent runs to fit device memory")
        pending += [b for b in build_batches(label, functions, [d], runs, br, max_fes, shifted, base_seed, name)
                    if any(b.key(r) not in done for r in b.runs)]
    n_runs = sum(len(b.runs) for b in pending)
    print(f"[{label}] {len(pending)} batches / {n_runs} runs to execute -> {runs_file}", flush=True)
    if not pending:
        return runs_file
    t0 = time.time()

    def results():
        if workers <= 1:
            warm_up(dev, dt, min(dims), name)
            queue = list(pending)
            while queue:
                b = queue.pop(0)
                b, recs, error = _execute_safe(b, str(dev), dtype, width_multiple)
                if error == OUT_OF_MEMORY and len(b.runs) > 1:
                    # Split the batch and retry: the halves are new batches (own seeds), which
                    # changes nothing statistically; each run still has its own index and record.
                    half = len(b.runs) // 2
                    print(f"  {b.function} {b.dim}D runs {b.runs[0]}-{b.runs[-1]}: out of device memory, "
                          f"retrying as two batches of {half} and {len(b.runs) - half}", flush=True)
                    queue[:0] = [replace(b, runs=b.runs[:half]), replace(b, runs=b.runs[half:])]
                    continue
                yield b, recs, error
            return
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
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


# ----------------------------------------------------------------------------------------------
# Speed study
# ----------------------------------------------------------------------------------------------

def run_scaling(out: Path, functions: Sequence[str], dims: Sequence[int], batch_sizes: Sequence[int],
                max_fes: int, devices: Sequence[str], dtypes: Sequence[str], voa_runs: int,
                base_seed: int, width_multiple: int = 1, algorithm: str = "voa") -> Path:
    """Wall-clock time per run vs. dimension and number of concurrent runs, for one algorithm.

    Speed-up = reference seconds per run (NumPy, one run, one process; ``voa_runs`` runs timed per
    function and dimension, 0 skips them) / batched seconds per run (batch time / runs in batch). The
    column keeps the historical name ``voa_seconds_per_run`` for every algorithm. VOA writes to
    ``scaling/``, any other ``algorithm`` (ipop, ga, pso, de, abc) to ``scaling-<algorithm>/``. A
    batch that does not fit in device memory is recorded with ``out_of_memory`` and skipped."""
    ref_name, gpu_name = ALGORITHMS[algorithm]
    folder = out / ("scaling" if algorithm == "voa" else f"scaling-{algorithm}")
    folder.mkdir(parents=True, exist_ok=True)
    jsonl = folder / "scaling.jsonl"
    _write_metadata(folder, {"environment": environment_info(resolve_device(devices[0]))})
    with jsonl.open("a") as fh:
        for f in functions:
            for d in dims:
                voa_s = float("nan")
                if voa_runs > 0:
                    algo = _reference_algorithm(ref_name, f, d)
                    times = []
                    for r in range(voa_runs):
                        p = Problem(get_benchmark(f), d, max_fes)
                        t = time.perf_counter()
                        algo.run(p, np.random.default_rng(base_seed + r))
                        times.append(time.perf_counter() - t)
                    voa_s = float(np.mean(times))
                    print(f"  {f:17s} {d:5d}D {ref_name} (numpy, 1 run) {voa_s:8.3f} s/run", flush=True)
                for dev_name in devices:
                    dev = resolve_device(dev_name)
                    for dtype in dtypes:
                        try:
                            dt = resolve_dtype(dtype, dev)
                            if get_benchmark(f).needs_float64 and dev.type == "mps":
                                raise ValueError(f"{f} needs float64")
                        except ValueError as exc:
                            print(f"  skip {dev}/{dtype}: {exc}")
                            continue
                        warm_up(dev, dt, d, gpu_name)
                        for R in sorted(batch_sizes):
                            # Measured, not estimated: try the batch; the first R that runs out of
                            # memory ends this (function, dim, device, dtype) series.
                            try:
                                algo_b = _batched_algorithm(gpu_name, f, d, dev, dt, width_multiple)
                                res = algo_b.run(BatchProblem(get_benchmark(f), d, max_fes, R), base_seed)
                            except torch.cuda.OutOfMemoryError:
                                _free_device_memory(dev)
                                print(f"  skip {dev}/{dtype} R>={R} at {d}D: out of device memory", flush=True)
                                fh.write(json.dumps({"function": f, "dim": d, "max_fes": max_fes, "device": str(dev),
                                                     "dtype": dtype, "concurrent_runs": R,
                                                     "out_of_memory": True}) + "\n")
                                fh.flush()
                                break
                            per_run = res.seconds / R
                            row = {"algorithm": gpu_name, "function": f, "dim": d, "max_fes": max_fes, "device": str(dev),
                                   "device_name": environment_info(dev).get("cuda_device", str(dev)),
                                   "dtype": dtype, "width_multiple": width_multiple, "concurrent_runs": R,
                                   "batch_seconds": res.seconds,
                                   "seconds_per_run": per_run, "fes_per_second": R * max_fes / res.seconds,
                                   "voa_seconds_per_run": voa_s, "speedup": voa_s / per_run,
                                   "median_error": float(np.median(res.best_errors)),
                                   "peak_memory_gb": _gb(res.peak_memory_bytes),
                                   **({"batch_fill": algo_b.last_fill} if hasattr(algo_b, "last_fill") else {})}
                            fh.write(json.dumps(row) + "\n")
                            fh.flush()
                            mem = f", peak {row['peak_memory_gb']:.2f} GB" if row["peak_memory_gb"] else ""
                            print(f"  {f:17s} {d:5d}D {str(dev):6s} {dtype} R={R:4d}: {per_run:8.4f} s/run, "
                                  f"{row['fes_per_second']:.3e} FE/s, speed-up x{row['speedup']:.1f}{mem}", flush=True)
    _write_csv(folder / "scaling.csv", load_runs(jsonl))
    return jsonl


def _write_csv(path: Path, rows: List[Dict]) -> None:
    import csv

    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def default_workers() -> int:
    """Default number of worker processes: all CPU cores but one."""
    return max(1, (os.cpu_count() or 2) - 1)
