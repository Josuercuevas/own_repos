"""Command line: ``voa-gpu {doctor, run, reference, scaling, report}``.

    voa-gpu doctor                                   # check the machine before anything else
    voa-gpu reference --out results/paper --dims 30  # original VOA on the CPU (not SaVOA)
    voa-gpu run       --out results/paper --dims 30  # batched VOA on the GPU
    voa-gpu scaling   --out results/paper            # speed-up vs. dimension and concurrent runs
    voa-gpu report    --out results/paper            # REPORT.md + summary.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from .benchmarks import BENCHMARKS, FUNCTION_ORDER, BatchObjective
from .device import environment_info, resolve_device, resolve_dtype, supports_float64
from .experiments import (DEFAULT_SEED, RUNS, default_workers, run_gpu, run_reference, run_scaling,
                          warm_up)
from .voa import BatchedVOA, BatchProblem, VOAConfig, estimate_bytes_per_run, suggest_batch_runs


def _ints(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x]


def _strs(s: str) -> List[str]:
    return [x for x in s.split(",") if x]


def cmd_doctor(args: argparse.Namespace) -> int:
    """Environment, benchmark correctness on the device, a short end-to-end run. Exit 1 on failure."""
    ok = True
    dev = resolve_device(args.device)
    print("== environment")
    for k, v in environment_info(dev).items():
        print(f"  {k:22s} {v}")
    if args.device == "auto" and dev.type != "cuda":
        print("  WARNING: no CUDA device found; checking the code path on", dev)
    dtypes = ["float64", "float32"] if supports_float64(dev) else ["float32"]

    print("== benchmarks on the device vs. the original NumPy definitions, 30D, 256 random points")
    try:
        from savoa.benchmarks import get_benchmark as ref_benchmark
    except ImportError:
        print("  FAIL: savoa (../VOA_SelfAdaptive) is not installed; run scripts/setup_env.sh")
        return 1
    rng = np.random.default_rng(0)
    for dtype in dtypes:
        dt = resolve_dtype(dtype, dev)
        tol = 1e-9 if dt == torch.float64 else 5e-4
        worst = 0.0
        for key, b in BENCHMARKS.items():
            if b.needs_float64 and not supports_float64(dev):
                continue
            x = rng.uniform(b.lower, b.upper, (256, 30))
            want = ref_benchmark(key)(x)
            got = BatchObjective(b, 30, dev, dt).evaluate(torch.tensor(x, device=dev, dtype=dt)).cpu().double().numpy()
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
        res = BatchedVOA().run(BatchProblem("sphere", 30, 20_000, 8), 1, dev, dt)
        fes_ok = all(r.fes == 20_000 for r in res.runs)
        err = float(np.median(res.best_errors))
        good = fes_ok and err < 1e-3
        ok &= good
        print(f"  {dtype}: {'ok' if good else 'FAIL'}  {res.seconds:.2f}s, median error {err:.2e}, "
              f"budget respected: {fes_ok}")
        again = BatchedVOA().run(BatchProblem("sphere", 30, 20_000, 8), 1, dev, dt)
        same = np.array_equal(res.best_errors, again.best_errors)
        print(f"  {dtype}: same seed reproduces the same results: {same}")
        ok &= same

    print("== memory: largest batch of concurrent runs that fits (worst-case DoE settings)")
    cfg = VOAConfig(growth_rate_strong=8, growth_rate_common=8)
    for d in (30, 100, 1000):
        dt = resolve_dtype(dtypes[0], dev)
        per = estimate_bytes_per_run(cfg, d, dt) / 2**20
        fits = (suggest_batch_runs(cfg, d, dt, dev, 100_000) if dev.type == "cuda"
                else "n/a (free memory is only queried on CUDA)")
        print(f"  {d:5d}D {dtypes[0]}: ~{per:8.1f} MiB per run -> concurrent runs that fit: {fits}")
    print("== RESULT:", "OK" if ok else "FAILED")
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    for dtype in args.dtypes:
        run_gpu(Path(args.out), args.functions, args.dims, args.runs, args.max_fes, args.shifted,
                args.seed, args.device, dtype, args.batch_runs, args.width_multiple, args.label, args.workers)
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    run_reference(Path(args.out), args.functions, args.dims, args.runs, args.max_fes, args.shifted,
                  args.seed, args.workers)
    return 0


def cmd_scaling(args: argparse.Namespace) -> int:
    run_scaling(Path(args.out), args.functions, args.dims, args.batch_sizes, args.max_fes, args.devices,
                args.dtypes, args.reference_runs, args.seed, args.width_multiple)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import write_report

    print(f"report written to {write_report(Path(args.out))}")
    return 0


def _protocol_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", required=True, help="study folder, e.g. results/paper")
    p.add_argument("--dims", type=_ints, default=[30])
    p.add_argument("--functions", type=_strs, default=list(FUNCTION_ORDER))
    p.add_argument("--runs", type=int, default=RUNS)
    p.add_argument("--max-fes", type=int, default=None, help="override the dissertation budget")
    p.add_argument("--shifted", action="store_true", help="random location shift f(x - o)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="voa-gpu", description="GPU-accelerated Virus Optimization Algorithm")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="check the device, the benchmarks and a short run")
    d.add_argument("--device", default="auto")
    d.set_defaults(func=cmd_doctor)

    r = sub.add_parser("run", help="dissertation protocol with the batched VOA (resumable)")
    _protocol_args(r)
    r.add_argument("--device", default="auto", help="auto | cuda | cuda:N | cpu | mps")
    r.add_argument("--dtypes", type=_strs, default=["float64"], help="float64 and/or float32")
    r.add_argument("--batch-runs", type=int, default=RUNS,
                   help="concurrent runs per batch (reduced automatically to fit device memory)")
    r.add_argument("--width-multiple", type=int, default=1)
    r.add_argument("--label", default=None, help="result-set name (default voa-<device>-<dtype>)")
    r.add_argument("--workers", type=int, default=1,
                   help="CPU only: run batches in this many single-thread processes")
    r.set_defaults(func=cmd_run)

    ref = sub.add_parser("reference", help="the original VOA on the CPU (NumPy; not SaVOA), same protocol")
    _protocol_args(ref)
    ref.add_argument("--workers", type=int, default=default_workers())
    ref.set_defaults(func=cmd_reference)

    s = sub.add_parser("scaling", help="time per run vs. dimension and number of concurrent runs")
    s.add_argument("--out", required=True)
    s.add_argument("--functions", type=_strs, default=["sphere", "rastrigin", "griewank", "weierstrass"])
    s.add_argument("--dims", type=_ints, default=[30, 100, 1000])
    s.add_argument("--batch-sizes", type=_ints, default=[1, 4, 16, 30, 64, 128])
    s.add_argument("--max-fes", type=int, default=200_000)
    s.add_argument("--devices", type=_strs, default=["auto"])
    s.add_argument("--dtypes", type=_strs, default=["float64", "float32"])
    s.add_argument("--reference-runs", type=int, default=3, help="CPU reference runs to average (0: skip)")
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--width-multiple", type=int, default=1)
    s.set_defaults(func=cmd_scaling)

    rep = sub.add_parser("report", help="REPORT.md + summary.csv from every result set in --out")
    rep.add_argument("--out", required=True)
    rep.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
