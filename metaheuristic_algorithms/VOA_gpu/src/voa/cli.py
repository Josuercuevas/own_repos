"""Command line of the VOA-GPU study.

    voa-gpu doctor                                # check the machine and the installation
    voa-gpu voa      --out results/study          # a reference algorithm (NumPy, one run per CPU process)
    voa-gpu gpu      --out results/study          # its batched version on a PyTorch device
    voa-gpu scaling  --out results/study          # time vs. dimension and concurrent runs
    voa-gpu report   --out results/study          # REPORT.md, summary.csv, speed_summary.csv
    voa-gpu figures  --out results/study          # figures/*.pdf, *.png
    --algorithm voa (default) | ipop | ga | pso | de | abc selects the algorithm of voa / gpu / scaling:
    VOA / VOA-GPU, IPOP-CMA-ES / IPOP-CMA-ES-GPU, or a fixed-population baseline and its batched version.

``voa`` and ``gpu`` follow the dissertation's protocol (16 functions, 30/100/1000D, 1e6/2e6/5e6 FEs,
30 runs) unless told otherwise, and are resumable.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from .benchmarks import BENCHMARKS, FUNCTION_ORDER
from .config import RUNS, VOAConfig
from .device import environment_info, resolve_device, resolve_dtype, supports_float64
from .experiments import DEFAULT_SEED, default_workers, run_gpu, run_scaling, run_voa, warm_up
from .gpu import VOAGPU, BatchProblem, estimate_bytes_per_run, suggest_batch_runs


def _ints(text: str) -> List[int]:
    return [int(x) for x in text.split(",") if x]


def _strs(text: str) -> List[str]:
    return [x for x in text.split(",") if x]


# ----------------------------------------------------------------------------------------------
# doctor
# ----------------------------------------------------------------------------------------------

def cmd_doctor(args: argparse.Namespace) -> int:
    """Environment, benchmarks on the device, a short end-to-end run, reproducibility, memory.
    Exit code 1 if anything fails."""
    ok = True
    dev = resolve_device(args.device)
    print("== environment")
    for k, v in environment_info(dev).items():
        print(f"  {k:22s} {v}")
    if args.device == "auto" and dev.type != "cuda":
        print(f"  WARNING: no CUDA device found; checking the code path on {dev}")
    dtypes = ["float64", "float32"] if supports_float64(dev) else ["float32"]

    print(f"== benchmarks on {dev} vs. NumPy (the values VOA computes), 30D, 256 random points")
    rng = np.random.default_rng(0)
    for dtype in dtypes:
        dt = resolve_dtype(dtype, dev)
        tol = 1e-9 if dt == torch.float64 else 5e-4
        worst = 0.0
        for key, b in BENCHMARKS.items():
            eval_dt = torch.float64 if b.needs_float64 else dt
            if eval_dt == torch.float64 and not supports_float64(dev):
                continue
            x = rng.uniform(b.lower, b.upper, (256, 30))
            want = b(x)
            got = b(torch.tensor(x, device=dev, dtype=eval_dt)).cpu().double().numpy()
            err = float(np.max(np.abs(got - want) / np.maximum(1.0, np.abs(want))))
            worst = max(worst, err)
            if not err < tol:
                ok = False
                print(f"  FAIL {dtype} {key}: relative error {err:.2e} > {tol:.0e}")
        print(f"  {dtype}: worst relative error {worst:.2e} (tolerance {tol:.0e})")

    print("== end-to-end: sphere 30D, 20,000 FEs, 8 concurrent runs")
    for dtype in dtypes:
        dt = resolve_dtype(dtype, dev)
        warm_up(dev, dt, 30)
        algo = VOAGPU(VOAConfig(), dev, dt)
        first = algo.run(BatchProblem("sphere", 30, 20_000, 8), 1)
        again = algo.run(BatchProblem("sphere", 30, 20_000, 8), 1)
        budget = all(r.fes == 20_000 for r in first.runs)
        err = float(np.median(first.best_errors))
        same = np.array_equal(first.best_errors, again.best_errors)
        good = budget and err < 1e-3 and same
        ok &= good
        print(f"  {dtype}: {'ok' if good else 'FAIL'}  {first.seconds:.2f}s, median error {err:.2e}, "
              f"budget respected: {budget}, same seed reproduces: {same}")

    print("== memory: concurrent runs that fit (worst-case growth rates 8/8)")
    cfg = VOAConfig(growth_rate_strong=8, growth_rate_common=8)
    dt = resolve_dtype(dtypes[0], dev)
    for d in (30, 100, 1000):
        fits = suggest_batch_runs(cfg, d, dt, dev, 100_000) if dev.type == "cuda" else "n/a (CUDA only)"
        print(f"  {d:5d}D {dtypes[0]}: ~{estimate_bytes_per_run(cfg, d, dt) / 2**20:7.1f} MiB per run -> {fits}")
    print("== RESULT:", "OK" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------------------------

def cmd_voa(args: argparse.Namespace) -> int:
    run_voa(Path(args.out), args.functions, args.dims, args.runs, args.max_fes, args.shifted, args.seed,
            args.workers, args.algorithm)
    return 0


def cmd_gpu(args: argparse.Namespace) -> int:
    for dtype in args.dtypes:
        run_gpu(Path(args.out), args.functions, args.dims, args.runs, args.max_fes, args.shifted, args.seed,
                args.device, dtype, args.batch_runs, args.width_multiple, args.label, args.workers,
                args.algorithm)
    return 0


def cmd_scaling(args: argparse.Namespace) -> int:
    run_scaling(Path(args.out), args.functions, args.dims, args.batch_sizes, args.max_fes, args.devices,
                args.dtypes, args.voa_runs, args.seed, args.width_multiple, args.algorithm)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .analysis import write_report

    print(f"report written to {write_report(Path(args.out))}")
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from .figures import write_figures

    paths = write_figures(Path(args.out))
    print(f"{len(paths)} files written to {Path(args.out) / 'figures'}")
    return 0


def _protocol(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", required=True, help="study folder, e.g. results/study")
    p.add_argument("--dims", type=_ints, default=[30, 100, 1000], help="comma-separated dimensions")
    p.add_argument("--functions", type=_strs, default=list(FUNCTION_ORDER),
                   help="comma-separated benchmark names (default: all 16)")
    p.add_argument("--runs", type=int, default=RUNS, help="independent runs per case")
    p.add_argument("--max-fes", type=int, default=None, help="override the dissertation's budget")
    p.add_argument("--shifted", action="store_true", help="randomly location-shifted instances f(x - o)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _algorithm(p)


def _algorithm(p: argparse.ArgumentParser) -> None:
    p.add_argument("--algorithm", choices=["voa", "ipop", "ga", "pso", "de", "abc"], default="voa",
                   help="voa: VOA / VOA-GPU (default); ipop: IPOP-CMA-ES / IPOP-CMA-ES-GPU; "
                        "ga, pso, de, abc: the fixed-population baselines and their batched versions")


def build_parser() -> argparse.ArgumentParser:
    """The ``voa-gpu`` argument parser: doctor, voa, gpu, scaling, report, figures."""
    p = argparse.ArgumentParser(prog="voa-gpu", description="Batched (GPU) metaheuristics against their "
                                "references: VOA, IPOP-CMA-ES, GA, PSO, DE and ABC. Experiments and analysis.")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="check the device, the benchmarks and a short run")
    d.add_argument("--device", default="auto")
    d.set_defaults(func=cmd_doctor)

    v = sub.add_parser("voa", help="reference algorithm (--algorithm; NumPy) on the CPU, one run per process")
    _protocol(v)
    v.add_argument("--workers", type=int, default=default_workers(), help="CPU processes (default: cores - 1)")
    v.set_defaults(func=cmd_voa)

    g = sub.add_parser("gpu", help="batched version of --algorithm on a PyTorch device")
    _protocol(g)
    g.add_argument("--device", default="auto", help="auto | cuda | cuda:N | cpu | mps")
    g.add_argument("--dtypes", type=_strs, default=["float64"], help="float64 and/or float32")
    g.add_argument("--batch-runs", type=int, default=RUNS, help="concurrent runs per batch (reduced to fit memory)")
    g.add_argument("--width-multiple", type=int, default=1, help="VOA-GPU: round padded widths up to a multiple")
    g.add_argument("--label", default=None, help="result-set name (default <ALGORITHM>-GPU-<device>-<dtype>, e.g. VOA-GPU-cuda-float64)")
    g.add_argument("--workers", type=int, default=1, help="--device cpu only: single-thread worker processes")
    g.set_defaults(func=cmd_gpu)

    s = sub.add_parser("scaling", help="time per run vs. dimension and number of concurrent runs")
    s.add_argument("--out", required=True, help="writes <out>/scaling[-<algorithm>]/")
    s.add_argument("--functions", type=_strs, default=["sphere", "rastrigin", "griewank", "weierstrass"])
    s.add_argument("--dims", type=_ints, default=[30, 100, 1000])
    s.add_argument("--batch-sizes", type=_ints, default=[1, 4, 16, 30, 64, 128, 256],
                   help="numbers of concurrent runs R to time")
    s.add_argument("--max-fes", type=int, default=200_000, help="budget of every timed run")
    s.add_argument("--devices", type=_strs, default=["auto"], help="comma-separated, e.g. cuda or cuda,cpu")
    s.add_argument("--dtypes", type=_strs, default=["float64", "float32"])
    s.add_argument("--voa-runs", type=int, default=3,
                   help="reference runs timed on one core per (function, dim), for any --algorithm; 0 skips them")
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--width-multiple", type=int, default=1, help="VOA-GPU: round padded widths up to a multiple")
    _algorithm(s)
    s.set_defaults(func=cmd_scaling)

    for name, func, text in (("report", cmd_report, "REPORT.md, summary.csv and speed_summary.csv"),
                             ("figures", cmd_figures, "figures/*.pdf and *.png")):
        r = sub.add_parser(name, help=text + " from every result set in --out")
        r.add_argument("--out", required=True)
        r.set_defaults(func=func)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point of the ``voa-gpu`` command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
