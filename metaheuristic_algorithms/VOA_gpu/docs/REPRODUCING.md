# Reproducing the paper's results, step by step

This guide reproduces every result of the paper *Is the Virus Optimization Algorithm Suited to
GPUs?*: the equivalence of every batched implementation with its reference (VOA, IPOP-CMA-ES, GA,
PSO, DE, ABC), the speed of VOA-GPU and IPOP-CMA-ES-GPU on a GPU, and the suitability comparison of
all six algorithms.

The study has two parts that run on different machines, because they need different hardware:

| Step | Where | What | Time |
|---|---|---|---|
| 0 | any machine | install, tests, a 10-minute dry run of the whole pipeline | 15 min |
| 1 | a multi-core CPU machine | the reference runs: VOA and IPOP-CMA-ES in NumPy, one run per core; the GA/PSO/DE/ABC fidelity check | ~62 core-hours (~5 h on 14 cores) |
| 2 | a machine with an NVIDIA GPU | the batched runs, the speed studies, the six-algorithm speed comparison, the report and figures | ~6.5 h on an A100 |
| 3 | any machine | the statistics, tables and figures of the paper | minutes |

Everything ends up in one folder, `results/study/`. Every command is **resumable**: after an
interruption, run the same command again and only the missing runs are executed.

**Pre-computed results.** `results/` is not tracked by git. The authors' complete `results/study/`
(raw record of every run, about 50 MB) is published with the paper; see the paper's "Code and Data
Availability" statement. With it you can go straight to step 3, or check a subset of the runs
instead of repeating the ~70 hours of compute.

---

## What you need

* **Python ≥ 3.9** on both machines (the paper used Python 3.9 with PyTorch 2.8 on the workstation
  and Python 3.10 with PyTorch 2.14 on the GPU machine). `scripts/setup_env.sh` creates `.venv/` and
  installs PyTorch and this package; nothing else is needed.
* **Step 1:** as many CPU cores as you can get. The paper used a 15-core Apple M5 Pro with 14
  worker processes, about 5 hours of wall-clock time. The 1000-dimensional VOA runs are 83 % of the
  cost, and the longest single run took 71 minutes, so more than ~45 workers do not help.
* **Step 2:** an NVIDIA GPU with a recent driver (`nvidia-smi` works). The CUDA runtime comes inside
  the PyTorch wheel, so no CUDA toolkit is needed. The paper used one **A100-SXM4-40GB** (Google
  Cloud `a2-highgpu-1g`, driver 580, PyTorch 2.14.1, CUDA 13.0). Any CUDA GPU works:
  * in the protocol runs, batches that do not fit in memory are split automatically. In the
    `scaling` and `speed` studies, a batch size that does not fit is recorded as `out_of_memory` and
    left out of the speed-ups; on a GPU with less than 40 GB some large-R points at 1000D will be
    missing (VOA-GPU needs 36 GB at R = 256);
  * consumer GPUs run float64 at 1/32–1/64 of their float32 speed, so their float64 timings will be
    much slower than the paper's.
* About 50 MB of disk for the results.

---

## Step 0 — Install and check (any machine, 15 minutes)

```bash
git clone <this repository>
cd <repository>/metaheuristic_algorithms/VOA_gpu
scripts/setup_env.sh              # creates .venv, installs torch + voa, runs `voa-gpu doctor`
source .venv/bin/activate
pytest                            # ~1 min, all tests; the CUDA tests run only when a GPU is present
```

`voa-gpu doctor` must end with `RESULT: OK`. On a GPU machine, if it reports
`cuda_available False`, the driver is older than the wheel's CUDA: reinstall with a matching wheel,
e.g. `TORCH_INDEX=cu126 scripts/setup_env.sh`.

**Dry run of the whole pipeline** (3 runs × 20,000 FEs per case, about 10 minutes). It exercises
every stage of steps 1 and 2, here on the CPU, and writes `results/study_quick/`:

```bash
QUICK=1 scripts/run_cpu_reference.sh                 # step 1 in miniature
QUICK=1 DEVICE=cpu scripts/run_a100.sh               # step 2 in miniature (DEVICE=cuda on a GPU)
less results/study_quick/REPORT.md                   # every comparison should read "="
```

`pytest -m slow` runs only the statistical tests (under a minute), which compare the distributions of
VOA-GPU and VOA (errors, replications, intensity) on 7 functions; plain `pytest` includes them.

---

## Step 1 — CPU reference runs (multi-core machine, ~62 core-hours)

Run inside `tmux` (or `screen`) so that closing the terminal does not stop it:

```bash
cd <repository>/metaheuristic_algorithms/VOA_gpu
tmux new -s reference
scripts/run_cpu_reference.sh 2>&1 | tee cpu_reference.log    # ends with "=== CPU REFERENCE DONE"
#   Ctrl-b d detaches; `tmux attach -t reference` comes back
```

* `WORKERS=<n>` sets the number of processes (default: all cores but one). Each run is
  single-threaded, so `n` processes use `n` cores.
* `python scripts/status.py results/study --watch 60` shows progress and the time left.
* The machine can sleep or reboot: start the same command again and it continues.

It writes:

| Folder | Content | Runs | Cost |
|---|---|---|---|
| `results/study/IPOP-CMA-ES/` | IPOP-CMA-ES: 30D, 30D shifted, 100D | 1,410 | ~9 core-hours |
| `results/study/VOA/` | VOA: 30D, 30D shifted, 100D, 1000D | 1,890 | ~52 core-hours (1000D: ~51) |
| `results/study/GA/`, `PSO/`, `DE/`, `ABC/` and `GA-GPU-cpu-float64/` etc. | the four baselines, reference and batched (on the CPU): 30D, 30D shifted, 100D | 4 × 2 × 1,410 | well under an hour on 14 cores |

Each case has 30 runs with the dissertation's budgets: 10⁶ FEs at 30D, 2×10⁶ at 100D and 5×10⁶ at
1000D. The seeds depend only on the base seed (20261221), the algorithm, the function, the dimension
and the run index. The same runs are drawn on any machine, with any number of workers, in any
order.

---

## Step 2 — GPU runs (NVIDIA GPU, ~6.5 hours on an A100)

**2a. Copy the code and the reference runs to the GPU machine.** From the parent folder of
`VOA_gpu`, on the CPU machine:

```bash
COPYFILE_DISABLE=1 tar czf voa_gpu.tgz --exclude=.venv --exclude=__pycache__ \
    --exclude=.pytest_cache --exclude='VOA_gpu/results/study_quick' VOA_gpu
scp voa_gpu.tgz <user>@<gpu-machine>:~/
```

For a cloud VM, start it first and use the provider's copy command, for example on Google Cloud:
`gcloud compute instances start <vm> --zone <zone>`, then
`gcloud compute scp voa_gpu.tgz <vm>:~/ --zone <zone> --tunnel-through-iap`.

**2b. Unpack and install** (on the GPU machine):

```bash
tar xzf voa_gpu.tgz && cd VOA_gpu
scripts/setup_env.sh                       # must print "GPU available True" and end with "== RESULT: OK"
```

**2c. Run everything** (inside `tmux`):

```bash
tmux new -s gpu
scripts/run_a100.sh 2>&1 | tee gpu.log     # ends with "=== ALL DONE"
```

`run_a100.sh` checks that the reference runs of step 1 are present. It then runs the tests and
`voa-gpu doctor`, and adds to `results/study/`:

| Stage | Output | A100 time |
|---|---|---|
| `gpu`, `shifted` | `VOA-GPU-cuda-float64/`, `VOA-GPU-cuda-float32/`: the VOA protocol, batches of 30 runs | ~1 h |
| `ipop` | `IPOP-CMA-ES-GPU-cuda-float64/`: the IPOP-CMA-ES protocol | ~1 h 50 min |
| `scaling` | `scaling/`: VOA-GPU time per run vs. dimension and R = 1…256 concurrent runs (VOA timed on the VM's CPU) | ~30 min |
| `ipop-scaling` | `scaling-ipop/`: the same for IPOP-CMA-ES-GPU, R = 1…128 | ~10 min |
| `profile` | `profile/eigh.jsonl`: batched eigendecomposition timings | < 1 min |
| `speed` | `speed/scaling*/`: VOA, GA, PSO, DE, ABC and IPOP-CMA-ES, each batched (R = 1…256) vs. its reference on one core of the VM, float64, 4 functions, 30/100/1000D (IPOP-CMA-ES: 30/100D) | ~3 h |
| `report`, `figures` | `REPORT.md`, `summary.csv`, `figures/` | < 1 min |

The log is also appended to `results/study/a100_run.log`. A stage that has finished is skipped when
the script is started again.

The `speed` stage is a timing measurement: nothing else may run on the machine meanwhile, or the
timings are distorted.

`PART` selects a part of step 2:

| Command | Runs |
|---|---|
| `scripts/run_a100.sh` (`PART=all`) | every stage above |
| `PART=ipop scripts/run_a100.sh` | only the IPOP-CMA-ES-GPU stages (needs `IPOP-CMA-ES/` from step 1) |
| `PART=speed scripts/run_a100.sh` | only the six-algorithm speed comparison; needs no reference runs |

IPOP-CMA-ES is timed at 30 and 100 dimensions only. Its full-covariance updates make a 1000D series
cost about a day on an A100 (limited to R ≤ 30 by memory). To include it anyway, set
`IPOP_SPEED_DIMS=30,100,1000`; the paper does not use it. On a study that already has
`speed/scaling-ipop/DONE`, delete that file first (30 and 100D are then measured again).
`PART=speed` also writes the report, whose last section summarizes the comparison.

**2d. Copy the results back and stop the machine.** On the CPU machine:

```bash
scp -r <user>@<gpu-machine>:~/VOA_gpu/results/study results/      # or: gcloud compute scp --recurse ...
```

Then stop or delete the cloud VM: it is billed while it runs.

---

## Step 3 — Statistics, tables and figures (any machine)

```bash
source .venv/bin/activate
voa-gpu report  --out results/study      # REPORT.md + summary.csv: every set against its reference
voa-gpu figures --out results/study      # figures/: convergence, errors, speed
```

`REPORT.md` compares every result set with its reference, case by case: two-sided Mann–Whitney
with Holm correction, Vargha–Delaney A12, and the ratio of iterations.
* VOA-GPU-* is compared with VOA.
* IPOP-CMA-ES-GPU-* is compared with IPOP-CMA-ES, GA-GPU-* with GA, and so on.
* Different algorithms are never compared by solution quality; only their speed-ups are compared.
  The last section of `REPORT.md` ("GPU suitability") and `speed_summary.csv` give, for every
  algorithm, dimension and number of concurrent runs R, the median speed-up over its own one-core
  reference, read from `speed/`.

The paper's tables, figures and quoted numbers come from the paper sources. Its
`scripts/make_assets.py` reads `results/study/` and adds the equivalence analysis: TOST on A12 with
margin 0.14, bootstrap confidence intervals, and the aggregate effect.

```bash
cd <paper sources>                       # distributed with the paper
pip install matplotlib                   # once, if the venv was made without the [dev] extra
<VOA_gpu>/.venv/bin/python scripts/make_assets.py --repo <VOA_gpu>   # tables/*.tex, figures/*.pdf
#   reads results/study, including results/study/speed (--speed <folder> to read it elsewhere)
tectonic main.tex                        # or: latexmk -pdf main.tex
```

---

## What you should find

These are the paper's results; `tables/numbers.tex` holds every number quoted in the text.

**Fidelity.**

* VOA-GPU in float64: 63 of 63 cases equal to VOA after correction. Mean A12 = 0.501
  [0.478, 0.524].
* IPOP-CMA-ES-GPU: 47 of 47 cases equal to IPOP-CMA-ES, with no raw p < 0.05. Mean A12 = 0.492.
* VOA-GPU in float32: 59 of 63 cases equal. The others differ by the float32 precision floor
  (Ackley stalls at 2⁻²⁰).

**Speed.**

* The 1,890-run VOA protocol takes 37 minutes on the A100 in float64, against 52.5 core-hours:
  85× overall and 101× at 1000D. That is 5.7× faster than an ideal 15-core execution.
* IPOP-CMA-ES gains far less: 110 minutes against 9.2 core-hours.

**Suitability.** Each algorithm's speed-up is measured against its own one-core version, on the A100 VM
(last section of `REPORT.md`).
* With 30 runs at once, VOA's speed-up is comparable to those of GA, PSO, DE and ABC: the highest at
  30D (12.9× against 3.5–9.0×) and within their range at 100D (15.6× against 4.8–20.1×) and 1000D
  (68× against 25–157×).
* With few runs, VOA gains the most at 30D and 1000D. A single 1000D run is 21.6× faster than on one
  core; no other algorithm exceeds 5.3×. At 100D the GA is slightly ahead at every batch size.
* As the number of runs grows, the fixed-population algorithms overtake VOA (at 1000D the GA from 16
  runs, DE from 30, PSO from 64, ABC from 128) and reach 41–169× at 100D. VOA levels off at about
  40–70×; at 1000D it is limited by GPU memory, 36 GB at 256 runs.
* IPOP-CMA-ES reaches 3.0× at 30D and 8.6× at 100D with 30 runs.

The exact numbers are in `results/study/speed/*/scaling.csv`.

Your numbers will not be bit-identical to the paper's, for two reasons:
* **GPU random numbers.** The GPU streams depend on the device type and PyTorch version.
* **Floating-point details.** BLAS and eigensolver rounding differ between machines.

What must reproduce is the statistics. Every float64 verdict should be "=", and the aggregate A12
should be close to 0.5. The speed-ups depend on the GPU and the CPU, and scale with their relative
speed.

---

## Reproducibility notes

* **Seeds.** One base seed, `--seed 20261221`, determines everything.
  * NumPy runs use `SeedSequence(base, spawn_key=(algorithm, function, dim, run, shifted))`.
  * GPU batches derive their seed the same way from their first run index.
  * Shifted instances use their own stream, so VOA, VOA-GPU, IPOP-CMA-ES and IPOP-CMA-ES-GPU see
    identical shifts.
* **Same seed, same result.** Re-running a batch with the same seed on the same device reproduces
  it exactly; `voa-gpu doctor` checks this.
* **Run records.** Every run is one line of `runs.jsonl`: final error, FEs, iterations, seconds, a
  convergence trace and the population history. `metadata.json` records the command, hardware,
  driver and library versions of the most recent invocation that wrote to the set. (Some recorded
  commands of the paper's run differ from the scripts: `VOA/` was launched from Python directly, so
  its command reads `-c`, and `IPOP-CMA-ES/`, `IPOP-CMA-ES-GPU-cuda-float64/` and `scaling-ipop/`
  were written to a folder later merged into `results/study`, with the same default seed. The sets
  are what the scripts produce.)
* **One thread per run.** The scripts pin the BLAS libraries to one thread per process, so that a
  reference run measures one core.
* **Other settings.** Use environment variables or `voa-gpu --help`. For example,
  `DEVICE=cuda:1`, `BATCH_RUNS=30`, `SEED=...`, `DIMS=30,100`. A different budget is
  `--max-fes N` on the individual commands.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `missing results/study/VOA/runs.jsonl (CPU reference runs)` | finish step 1, and copy `results/study/` to the GPU machine before step 2 |
| `doctor` prints `cuda_available False` | the driver is older than the wheel's CUDA build: e.g. `TORCH_INDEX=cu126 scripts/setup_env.sh` |
| `CUDA out of memory` messages | protocol runs: none needed, the batch is split in two and retried, and the split is recorded (`batch_size` < 30); `scaling`/`speed`: that batch size is recorded as `out_of_memory` and left out |
| `status.py` shows a set as incomplete | check that its stage has finished; IPOP-CMA-ES and the baselines have no 1000D part |
| A run stopped (SSH dropped, VM preempted) | start the same command again; finished runs are skipped |
| `voa-gpu: command not found` | `source .venv/bin/activate` |
| Very slow float64 on a consumer GPU | expected (float64 at 1/32–1/64 speed); the fidelity results are unaffected |
