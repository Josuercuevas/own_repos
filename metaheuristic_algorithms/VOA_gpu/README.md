# VOA-GPU: the Virus Optimization Algorithm on a GPU

This package holds two implementations of the **continuous Virus Optimization Algorithm** (VOA;
Liang & Cuevas, *Engineering Optimization* 48(1), 2016; J. R. Cuevas, PhD dissertation, Ch. 3) and
the harness that compares them for the paper:

| Name | Module | What it is |
|---|---|---|
| **VOA** | `voa.cpu` | the original algorithm as published: NumPy, one run, one CPU core. The baseline. |
| **VOA-GPU** | `voa.gpu` | the same algorithm, restructured so that many runs advance together as tensor operations on a PyTorch device (CUDA is the target; the CPU and Apple MPS also work). |

VOA-GPU is the same algorithm as VOA, so the claim to test is **same solution quality in much less
time**. [`docs/DESIGN.md`](docs/DESIGN.md) explains how VOA is mapped to the GPU, the evidence that
the two are equivalent, the protocol and the known issues.

## Quick start on a GPU machine

You need an NVIDIA driver (`nvidia-smi` works) and Python ≥ 3.9. The CUDA runtime comes inside the
PyTorch wheel, so no CUDA toolkit is needed.

```bash
cd metaheuristic_algorithms/VOA_gpu
scripts/setup_env.sh                      # venv + torch + this package, then `voa-gpu doctor`
source .venv/bin/activate
pytest                                    # fast tests, the CUDA ones included (~1 min)
pytest -m slow                            # VOA-GPU vs VOA distributions, CPU and GPU (~10 min)
QUICK=1 scripts/run_paper_experiments.sh  # whole pipeline, 3 runs x 20,000 FEs (minutes)
scripts/run_paper_experiments.sh          # the full study -> results/paper/REPORT.md + figures/
```

* `voa-gpu doctor` must end with `RESULT: OK`. It compares every benchmark on the device with
  NumPy, runs a short optimisation, checks that it reproduces, and prints the memory model.
* If the driver is older than the CUDA build of the default wheel, `doctor` reports
  `cuda_available False`. Reinstall with the matching wheel, e.g. `TORCH_INDEX=cu118 scripts/setup_env.sh`.
* Every stage is resumable: re-run the same command after an interruption. You can run single
  stages (`scripts/run_paper_experiments.sh gpu report figures`) and choose settings with
  environment variables (`OUT`, `DIMS`, `WORKERS`, `DEVICE`, `BATCH_RUNS`, `SEED`); see the script header.
* The `voa` stage is the expensive one. It runs on CPU cores and needs about 19 core-hours per
  function at 1000D. To save GPU-machine time, you can run it on any multi-core machine and copy
  `results/paper/VOA/` next to the GPU results. The seeds don't depend on the machine.

### On a cloud GPU VM (no VOA rerun)

`scripts/run_gpu_vm.sh` runs the tests, the GPU study, the speed study, the report and the figures
in one go. It copies the VOA runs from `results/mac_m5pro/VOA`, so the VM does not repeat the
52 core-hours of VOA. Start it with `nohup` so it keeps running after you disconnect:

```bash
OUT=results/gcp_a100 nohup scripts/run_gpu_vm.sh > a100.log 2>&1 &
tail -f a100.log      # ends with "=== ALL DONE"
```

The second algorithm of the study, IPOP-CMA-ES (reference `voa.ipop`, batched `voa.ipop_gpu`), has
its own script, which also copies the CPU reference runs from `results/mac_m5pro`:

```bash
OUT=results/gcp_a100 nohup scripts/run_ipop_vm.sh > ipop.log 2>&1 &
tail -f ipop.log      # ends with "=== ALL DONE"
```

## Command line

```bash
voa-gpu doctor                                                      # check the machine
voa-gpu gpu  --out results/paper --dims 30 --dtypes float64,float32 # VOA-GPU (CUDA if present)
voa-gpu voa  --out results/paper --dims 30 --workers 15             # VOA, one run per process
voa-gpu gpu  --out results/paper --dims 30 --device cpu --workers 7 --batch-runs 6  # VOA-GPU without a GPU
voa-gpu scaling --out results/paper                                 # time vs. dimension and batch size
voa-gpu report  --out results/paper                                 # REPORT.md + summary.csv
voa-gpu figures --out results/paper                                 # figures/*.pdf|png
```

Add `--algorithm ipop` to `voa`, `gpu` and `scaling` for IPOP-CMA-ES (NumPy, result set `IPOP-CMA-ES`)
and IPOP-CMA-ES-GPU (result sets `IPOP-CMA-ES-GPU-<device>-<dtype>`; speed study in `scaling-ipop/`).

Common options: `--functions sphere,rastrigin`, `--runs`, `--max-fes` (overrides the
dissertation's budget), `--shifted` (randomly shifted instances, the same for both algorithms),
`--device cuda:1|cpu|mps`, and `--batch-runs` (concurrent runs, reduced automatically to fit GPU memory).

`results/paper/` holds one folder per result set: `VOA/`, `VOA-GPU-cuda-float64/`,
`VOA-GPU-cuda-float32/` and `VOA-GPU-cpu-float64/`. Each has `runs.jsonl` (one record per run:
error, FEs, seconds, convergence trace, population history) and `metadata.json` (hardware and
software). The folder also gets `scaling/`, `REPORT.md`, `summary.csv` and `figures/`.

## Python API

```python
from voa import VOA, VOAGPU, BatchProblem, Problem, VOAConfig, get_benchmark, optimize
import numpy as np

# VOA: one run
res = VOA(VOAConfig()).run(Problem(get_benchmark("rastrigin"), dim=30, max_fes=100_000),
                           np.random.default_rng(1))
print(res.best_error, res.fes, res.iterations)

# VOA-GPU: 30 runs at once
res = optimize("rastrigin", dim=1000, max_fes=500_000, seed=1, n_runs=30, device="cuda")
print(res.seconds, res.best_errors)

problem = BatchProblem(get_benchmark("griewank"), dim=100, max_fes=10**6, n_runs=64)
res = VOAGPU(VOAConfig(n_strong=30), device="cuda", dtype="float32").run(problem, seed=7)
run0 = res.runs[0]       # a RunResult, as VOA returns: best_x, best_f, best_error, trace, history
```

## Layout

```
src/voa/
  config.py      VOAConfig, the dissertation's budgets and tuned settings (DoE tables)
  benchmarks.py  the 16 benchmark functions, one definition for NumPy and PyTorch
  result.py      RunResult and the convergence checkpoints, shared by both implementations
  cpu.py         VOA: Problem, the operators, the algorithm
  gpu.py         VOA-GPU: BatchProblem, the batched operators, the algorithm
  ipop.py        IPOP-CMA-ES, the reference implementation (NumPy, one run)
  ipop_gpu.py    IPOP-CMA-ES-GPU: ragged population sizes, batched on a PyTorch device
  device.py      device/precision selection, synchronised timer, environment report
  experiments.py runners for VOA, VOA-GPU and the scaling study (resumable, JSONL)
  analysis.py    statistics (Mann-Whitney, Holm, A12) and REPORT.md
  figures.py     convergence, error and speed-up figures
  cli.py         the voa-gpu command
tests/           benchmarks, VOA (bit-for-bit regression), VOA-GPU operators and runs,
                 statistical equivalence, experiment pipeline
scripts/         setup_env.sh, run_paper_experiments.sh
docs/            DESIGN.md; diagrams/ (TikZ sources, PDF, PNG; build.sh)
```

## License

GPL-3.0-or-later, as the original VOA code.
