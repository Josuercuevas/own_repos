# VOA_gpu — GPU (CUDA) accelerated Virus Optimization Algorithm

A batched, GPU-resident implementation of the **continuous Virus Optimization Algorithm** (VOA;
Liang & Cuevas, *Engineering Optimization* 48(1), 2016; J. R. Cuevas, PhD dissertation, Ch. 3). It
comes with the experiment harness that compares it against the **original continuous VOA** for
solution quality and speed.

> **Baseline = the original VOA, not SaVOA.** Its NumPy implementation is the class `VOA` in
> `../VOA_SelfAdaptive/src/savoa/voa.py`. It lives in that package only because the SaVOA study used it
> as its baseline too. SaVOA (`savoa.SaVOA`) takes no part in this comparison.

* **Same algorithm** as the original VOA (`VOA` class in `voa.py`): strong/common classification, replication (Eq. 3-2/3-3),
  intensity rule, antivirus (Eq. 3-1), population cap. The implementation is checked operator by
  operator and statistically against the reference.
* **Restructured for the GPU**: many independent runs advance together. Every step is a tensor
  operation over runs × viruses × coordinates, with one host synchronisation per replication.
* **Runs on any PyTorch device**: `cuda` (the target), `cpu`, `mps` (Apple, float32 only).

**Read [`docs/DESIGN.md`](docs/DESIGN.md)** for the mapping to the reference, the GPU design, the
evidence of equivalence, the paper protocol and the known issues.

## Running it on a GPU machine

Requirements: an NVIDIA driver (`nvidia-smi` works), Python ≥ 3.9, and this whole repository
cloned (the CPU reference `../VOA_SelfAdaptive` must be next to this folder). The CUDA runtime comes
inside the PyTorch wheel; no CUDA toolkit is needed.

```bash
cd metaheuristic_algorithms/VOA_gpu
scripts/setup_env.sh                     # venv + torch + VOA reference + voa_gpu, then `voa-gpu doctor`
source .venv/bin/activate
pytest                                   # ~200 tests, including the CUDA tests on a GPU machine
QUICK=1 scripts/run_paper_experiments.sh # whole pipeline with 3 runs x 20,000 FEs (minutes)
scripts/run_paper_experiments.sh         # the full study -> results/paper/REPORT.md
```

* If the driver is older than the CUDA version of the default wheel, `voa-gpu doctor` reports
  `cuda_available False`. Re-run with the matching wheel: `TORCH_INDEX=cu118 scripts/setup_env.sh`
  (see https://pytorch.org for the index names).
* `voa-gpu doctor` must end with `RESULT: OK`. It checks every benchmark on the GPU against the
  NumPy reference, runs a short optimisation, checks reproducibility, and prints the memory model.
* Every stage is resumable: re-run the same command after an interruption. Stages can be run alone:
  `scripts/run_paper_experiments.sh gpu report`. Settings are environment variables (`OUT`, `DIMS`,
  `CPU_DIMS`, `WORKERS`, `DEVICE`, `BATCH_RUNS`, `SEED`); see the script header.

## Command line

```bash
voa-gpu doctor                                            # check the machine
voa-gpu run --out results/paper --dims 30 --dtypes float64,float32   # batched VOA (GPU if present)
voa-gpu reference --out results/paper --dims 30 --workers 15         # original VOA on the CPU
voa-gpu scaling --out results/paper                       # time vs. dimension and concurrent runs
voa-gpu report --out results/paper                        # REPORT.md + summary.csv
```

Useful options: `--functions sphere,rastrigin`, `--runs`, `--max-fes`, `--shifted` (same random
shifted instances as the reference harness), `--device cuda:0|cpu|mps`, `--batch-runs` (concurrent
runs; reduced automatically to fit GPU memory).

Output layout of `results/paper/`: one folder per result set (`reference/`, `voa-cuda-float64/`,
`voa-cuda-float32/`, `voa-cpu-float64/`), each with `runs.jsonl` (the record format of
`savoa-experiment`, plus device, dtype and batch fields) and `metadata.json` (hardware and software
versions). Also `scaling/scaling.csv`, `REPORT.md` and `summary.csv`.

## Python API

```python
from voa_gpu import BatchedVOA, BatchProblem, VOAConfig, get_benchmark, optimize

res = optimize("rastrigin", dim=1000, max_fes=500_000, seed=1, n_runs=30, device="cuda")
print(res.seconds, res.best_errors)              # wall time of the batch, error of each run

problem = BatchProblem(get_benchmark("griewank"), dim=100, max_fes=10**6, n_runs=64)
res = BatchedVOA(VOAConfig(n_strong=30, growth_rate_strong=2)).run(problem, seed=7,
                                                                   device="cuda", dtype="float32")
run0 = res.runs[0]                               # best_x, best_f, best_error, fes, trace, diagnostics
```

## Layout

```
src/voa_gpu/  voa.py (algorithm) · benchmarks.py · device.py · experiments.py · report.py · cli.py
tests/        operators, benchmarks, algorithm, statistical equivalence with the original VOA, CLI, devices
scripts/      setup_env.sh · run_paper_experiments.sh
docs/         DESIGN.md
```

## License

GPL-3.0-or-later, as the original VOA code.
