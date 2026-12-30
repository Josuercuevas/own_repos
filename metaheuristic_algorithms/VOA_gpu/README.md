# VOA-GPU: is the Virus Optimization Algorithm suited to GPUs?

Code and experiment harness of the paper *Is the Virus Optimization Algorithm Suited to GPUs? A
Verified Batched Formulation for Dynamic Population Sizes*.

Tensor frameworks run metaheuristics on GPUs by storing a population as a fixed-size array.
Algorithms whose population size changes during a run break this assumption: a batch of their
independent runs is *ragged*. This package batches such runs with a padded layout, prefix-sum
indexing and random-key selection. It uses one host synchronisation per iteration and no custom
kernels. It applies the formulation to two algorithms and, as a yardstick of GPU suitability, batches
four classical fixed-population algorithms with the same tools:

| Name | Module | What it is |
|---|---|---|
| **VOA** | `voa.cpu` | the original continuous Virus Optimization Algorithm (Liang & Cuevas, *Engineering Optimization* 48(1), 2016; J. R. Cuevas, PhD dissertation, Ch. 3), exactly as published: NumPy, one run per CPU core. Not the self-adaptive variant. |
| **VOA-GPU** | `voa.gpu` | VOA batched on a PyTorch device: many runs advance together. Its population grows and shrinks at every iteration. |
| **IPOP-CMA-ES** | `voa.ipop` | CMA-ES with restarts and doubling population (Auger & Hansen, CEC 2005), Hansen's default parameters. NumPy, one run per core. |
| **IPOP-CMA-ES-GPU** | `voa.ipop_gpu` | IPOP-CMA-ES batched with the same formulation. Its population doubles at restarts that runs reach at different times. |
| **GA, PSO, DE, ABC** | `voa.baselines` | real-coded GA (SBX, polynomial mutation), global-best PSO (constriction), DE/rand/1/bin, artificial bee colony; textbook operators, NumPy, one run per core. |
| **GA-GPU, PSO-GPU, DE-GPU, ABC-GPU** | `voa.baselines_gpu` | the same four, batched: fixed populations, so all runs advance in lock-step. |

Each batched implementation is verified against its reference: statistically indistinguishable
results, in much less time. Different algorithms are compared only by speed (the `speed` stage): how much each one gains
from the GPU over its own one-core version.

* **Reproduce the paper:** [`docs/REPRODUCING.md`](docs/REPRODUCING.md), a step-by-step guide.
* **Design and evidence:** [`docs/DESIGN.md`](docs/DESIGN.md). It covers how the algorithms are
  mapped to tensors, why the batched versions are the same algorithms, the protocol and the known
  issues.

## Quick start

You need Python ≥ 3.9. For the GPU you need an NVIDIA driver (`nvidia-smi` works); the CUDA runtime
comes inside the PyTorch wheel. The CPU and Apple MPS also work, for development.

```bash
cd <repository>/metaheuristic_algorithms/VOA_gpu
scripts/setup_env.sh                       # .venv + torch + this package, then `voa-gpu doctor`
source .venv/bin/activate
pytest                                     # all tests (~1 min); the CUDA ones only on a GPU
QUICK=1 scripts/run_cpu_reference.sh       # the whole pipeline in miniature (~10 min):
QUICK=1 DEVICE=cpu scripts/run_a100.sh     #   3 runs x 20,000 FEs -> results/study_quick/REPORT.md
```

`voa-gpu doctor` must end with `RESULT: OK`. It checks every benchmark on the device against NumPy,
runs a short optimisation, checks that it reproduces, and prints the memory model.

## The full study in three commands

Details, times and expected results: [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

```bash
scripts/run_cpu_reference.sh     # 1. multi-core CPU machine: VOA + IPOP-CMA-ES references (~62 core-hours),
                                 #    then GA/PSO/DE/ABC fidelity (reference + batched on the CPU)
scripts/run_a100.sh              # 2. GPU machine, after copying the folder: batched runs, speed studies,
                                 #    the six-algorithm speed comparison, report and figures (~6.5 h on an A100)
voa-gpu report --out results/study && voa-gpu figures --out results/study    # 3. anywhere
```

Both scripts are resumable, so after an interruption you run the same command again.
`python scripts/status.py results/study --watch 60` shows progress and the time left.

| Script | Purpose |
|---|---|
| `scripts/setup_env.sh` | one-time setup: `.venv`, PyTorch (choose the wheel with `TORCH_INDEX=cu126` etc.), this package, `doctor` |
| `scripts/run_cpu_reference.sh` | step 1: the NumPy reference runs of VOA and IPOP-CMA-ES, and the fidelity check of GA, PSO, DE and ABC |
| `scripts/run_a100.sh` | step 2: everything that needs the GPU, then the report and figures (any CUDA GPU) |
| `scripts/run_paper_experiments.sh` | the individual stages (`doctor gpu voa shifted cpu scaling ipop ipop-scaling profile baselines speed report figures`), used by the two scripts above; with no arguments it runs all of them; settings through environment variables (see its header) |
| `scripts/status.py` | progress bars and time left for a study folder |
| `scripts/profile_eigh.py` | timings of the batched eigendecomposition (the `profile` stage) |

## Command line

```bash
voa-gpu doctor                                                       # check the machine
voa-gpu voa  --out results/study --dims 30 --workers 15              # VOA, one run per process
voa-gpu gpu  --out results/study --dims 30 --dtypes float64,float32  # VOA-GPU (CUDA if present)
voa-gpu voa  --algorithm ipop --out results/study --dims 30          # IPOP-CMA-ES
voa-gpu gpu  --algorithm ipop --out results/study --dims 30          # IPOP-CMA-ES-GPU
voa-gpu gpu  --out results/study --dims 30 --device cpu --workers 7 --batch-runs 6   # batched code without a GPU
voa-gpu voa  --algorithm ga --out results/study --dims 30            # GA (also pso, de, abc)
voa-gpu gpu  --algorithm ga --out results/study --dims 30            # GA-GPU
voa-gpu scaling [--algorithm ipop|ga|pso|de|abc] --out results/study # time vs. dimension and concurrent runs
voa-gpu report  --out results/study                                  # REPORT.md, summary.csv, speed_summary.csv
voa-gpu figures --out results/study                                  # figures/*.pdf|png
```

Common options:
- `--functions sphere,rastrigin`, `--runs` and `--max-fes` (the latter overrides the dissertation's
  budget).
- `--shifted`: randomly shifted instances, identical for all algorithms.
- `--seed`: the base seed, default 20261221.
- `--device cuda:1|cpu|mps`.
- `--batch-runs`: concurrent runs. A protocol batch that does not fit in GPU memory is split in two
  and retried; in `scaling`, a batch size that does not fit is recorded as `out_of_memory`.

## Results layout

`results/study/` holds one folder per result set:

| Folder | Content |
|---|---|
| `VOA/`, `IPOP-CMA-ES/`, `GA/`, `PSO/`, `DE/`, `ABC/` | the NumPy references |
| `VOA-GPU-<device>-<dtype>/`, `IPOP-CMA-ES-GPU-…/`, `GA-GPU-…/` etc. | the batched implementations |
| `scaling/`, `scaling-ipop/` | the speed studies of VOA-GPU and IPOP-CMA-ES-GPU (`scaling.jsonl`) |
| `speed/scaling*/` | the suitability comparison: all six algorithms, references timed on the same machine |
| `profile/` | `eigh.jsonl`, batched eigendecomposition timings |
| `REPORT.md`, `summary.csv` | every set against its reference, per case |
| `speed_summary.csv` (and the last section of `REPORT.md`) | the median speed-up of each algorithm over its own one-core reference, per dimension and R |
| `figures/` | convergence, error distributions, speed |
| `*.log`, `gpu.txt` | console logs of the paper's runs; GPU name and memory |

Each result-set folder holds two files:
- `runs.jsonl`: one JSON record per run, with the error, FEs, iterations, seconds, convergence trace,
  population history and the batch's fill ratio.
- `metadata.json`: the command of the most recent invocation, hardware, driver and library versions.

A run whose key is already in `runs.jsonl` is never executed again.

## Python API

```python
import numpy as np
from voa import (VOA, VOAGPU, IPOPCMAES, IPOPGPU, BatchProblem, Problem, VOAConfig,
                 get_benchmark, optimize)

# VOA: one run
res = VOA(VOAConfig()).run(Problem(get_benchmark("rastrigin"), dim=30, max_fes=100_000),
                           np.random.default_rng(1))
print(res.best_error, res.fes, res.iterations)

# VOA-GPU: 30 runs at once
res = optimize("rastrigin", dim=1000, max_fes=500_000, seed=1, n_runs=30, device="cuda")
print(res.seconds, res.best_errors)

# IPOP-CMA-ES: one run, and 30 batched runs
res = IPOPCMAES().run(Problem(get_benchmark("rosenbrock"), 30, 200_000), np.random.default_rng(1))
batch = IPOPGPU(device="cuda").run(BatchProblem(get_benchmark("rosenbrock"), 30, 200_000, n_runs=30), seed=1)
run0 = batch.runs[0]     # a RunResult, as the references return: best_x, best_f, best_error, trace, history
```

## Layout

```
src/voa/
  config.py      VOAConfig, the dissertation's budgets and tuned settings (DoE tables)
  benchmarks.py  the 16 benchmark functions, one definition for NumPy and PyTorch
  result.py      RunResult and the convergence checkpoints, shared by all implementations
  cpu.py         VOA: Problem, the operators, the algorithm
  gpu.py         VOA-GPU: BatchProblem, the batched operators, the algorithm
  ipop.py        IPOP-CMA-ES (NumPy); its docstring is the specification of both IPOP versions
  ipop_gpu.py    IPOP-CMA-ES-GPU: ragged population sizes, batched on a PyTorch device
  baselines.py   GA, PSO, DE and ABC (NumPy); its docstring is the specification of both versions
  baselines_gpu.py  their batched versions (fixed populations, all runs in lock-step)
  device.py      device/precision selection, synchronised timer, environment report
  experiments.py resumable runners for the references, the batched versions and the speed studies
  analysis.py    statistics (Mann-Whitney, Holm, A12), REPORT.md and the speed summary
  figures.py     convergence, error and speed figures
  cli.py         the voa-gpu command
tests/           benchmarks; VOA bit-for-bit regression; VOA-GPU operators and runs; IPOP-CMA-ES and
                 IPOP-CMA-ES-GPU; GA, PSO, DE, ABC and their batched versions; statistical equivalence
                 (marked slow); the experiment pipeline and the speed summary
scripts/         setup, the two study scripts, stages, status, eigensolver profile
docs/            REPRODUCING.md, DESIGN.md, diagrams/ (TikZ sources, PDF, PNG; build.sh)
```

## License

GPL-3.0-or-later, as the original VOA code.
