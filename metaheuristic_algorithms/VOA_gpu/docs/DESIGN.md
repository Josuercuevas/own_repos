# GPU-VOA: design, equivalence with the original VOA, and experimental protocol

This document describes how the continuous Virus Optimization Algorithm (VOA; Liang & Cuevas 2016,
Dissertation Chapter 3) is mapped to a GPU, why the GPU version is the same algorithm as the
original, and how the comparison for the paper is run. The CPU reference is the original VOA,
class `VOA` in `VOA_SelfAdaptive/src/savoa/voa.py`. **It is not SaVOA**: the file only lives in the
SaVOA package because the SaVOA study used it as its baseline too. Its interpretation of the published algorithm
is documented in `VOA_SelfAdaptive/docs/SPECIFICATION.md`. Read that document first.

## 1. What is being compared

| Name in the results | What it is |
|---|---|
| `voa` (folder `reference/`) | the original continuous VOA, NumPy, one run per CPU process (class `VOA` of `voa.py`, not SaVOA) |
| `voa-cuda-float64` | this package on an NVIDIA GPU, double precision (same arithmetic as the reference) |
| `voa-cuda-float32` | the same, single precision (speed mode) |
| `voa-cpu-float64` | this package on the CPU. It separates the gain of restructuring the algorithm (batching and vectorisation) from the gain of the GPU hardware |

The claim to support is: **same solution quality (no significant difference from the reference),
in much less time.** Section 5 gives the evidence for the first part, and Section 6 the protocol for both.

## 2. Mapping of the algorithm

Notation: R = concurrent runs, W = padded population width, C = padded offspring width,
n = dimension. `P[r]` = population size of run r, `s[r] = min(n_strong, P[r])`.

| Step (Sec. of Ch. 3) | Original VOA (`voa.py`, class `VOA`) | GPU (`voa_gpu.voa.BatchedVOA`) |
|---|---|---|
| Initial population | `uniform(lo, hi, (n_initial, n))`, evaluated, stable-sorted | same, for R runs at once: tensor (R, n_initial, n) |
| Classification (3.3.2.1) | first `s` of the sorted population are strong | same; per-run `s[r]` |
| Replication (Eq. 3-2/3-3) | `parents = vstack(repeat(X[:s], gs), repeat(X[s:], gc))`; `child = v + sign·U(0,1)·scale·v`, scale = 1/intensity for strong, 1 for common | `child_parent_index` gives the same parent order (each parent's children together, strong ones first); `child = v·(1 + scale·U(−1,1))` |
| Budget | children cut to the remaining FEs | `n_children[r] = min(·, remaining[r])`; slots after that are padding |
| Infeasible coordinates | redrawn U(lo, hi) | same, elementwise `where` |
| Evaluation | `Problem.evaluate`, counts FEs, tracks the best point | only the valid children are gathered (no padding is evaluated), in memory-bounded chunks; FEs and the best point are tracked per run on the device |
| Pool + rank | `vstack` and stable argsort | `cat` and stable `argsort` per row (padding = +inf goes last) |
| Intensity (3.3.3.1) | +1 if the pooled mean is not lower than the previous pooled mean | same, per run |
| Antivirus (Eq. 3-1, 3.3.3.2) | `amount ~ U{0..m−s}`; worse-than-mean common viruses die first (worst first), then random better ones | `antivirus_keep`: same rule, all runs in parallel; the random choice uses the smallest of U(0,1) keys |
| Population cap | > 1000 → keep best `n_initial` | same |
| Stop | FE budget spent | per run; a finished run stays in the batch with zero children until all are done |

### 2.1 Where the random numbers are drawn differently (same distribution)

The GPU version draws its random numbers differently from the reference. The two cannot give
run-by-run identical results, but every random quantity has the same distribution:

* `sign·U(0,1)` with an independent fair sign is exactly `U(−1,1)`.
* Choosing `k` items uniformly without replacement = taking the `k` smallest of i.i.d. U(0,1) keys.
* `amount = ⌊U·(m−s+1)⌋` is uniform on {0, …, m−s} (clamped against float round-up).
* `v + a·v` is computed as `v·(1 + a)`: equal up to one rounding.
* All runs of a batch share one Philox stream (`torch.Generator`), so a run's random numbers
  depend on the batch it is in. Batches are fixed by (function, dimension, first run, batch size),
  and their seeds are derived from the base seed. The same batch on the same hardware and software
  reproduces bit-for-bit (`voa-gpu doctor` checks this).

`width_multiple > 1` pads tensors to fewer distinct shapes. It changes which random numbers fall
in padding slots, and therefore the stream, but not the algorithm.

## 3. GPU design

* **Two levels of parallelism.** Within a run, every virus × coordinate is independent in
  replication, repair and evaluation. Across runs, the 30 independent runs of the protocol (or
  any number) are advanced together. VOA populations are small (50–1000 viruses), so a single run
  at 30D cannot fill a GPU; batching runs is what makes the GPU worthwhile at low dimension.
* **Padded, sorted layout.** Population: X (R, W, n), F (R, W); padding has F = +inf, so ranking
  is a plain row-wise sort and every "first k of the sorted population" is a slice/mask.
* **One device→host synchronisation per replication.** The only values the host needs are the
  widths of the next tensors (max population, max offspring, total offspring) and a non-finite
  flag. They are fetched together in one transfer. Indices of the valid children are computed on
  the device with `searchsorted` (valid children are a prefix of each row), so `nonzero` and its
  implicit sync are never used.
* **One gather per compaction.** The sort permutation and the survivor compaction permutation are
  composed before the pool is gathered, so the (R, W+C, n) pool is read once.
* **Memory.** Peak ≈ 6 buffers of (R, W+C, n). Worst case per run:
  `max_population·(1+max(gs,gc))·n·bytes·6`, about 412 MiB at 1000D in float64 with growth rates 8.
  `voa-gpu run` reduces the batch size automatically to fit 60% of the free GPU memory.
  Objective evaluation is split into chunks of at most 2²⁶ scalars.
* **Precision.** float64 is the default and the precision of the reference. float32 is the speed
  mode, and it changes results in known ways:
  - error floors: about 1e-7 relative instead of 1e-16, and GPU float32 flushes subnormals, so
    errors on Sphere-like functions reach exactly 0 sooner;
  - Weierstrass is always evaluated in float64: its term `cos(2π·3²⁰·(x+0.5))` has an argument
    near 1e10, which float32 cannot resolve (the value at the optimum would be noise);
  - `prod |x_i|` in Schwefel 2.22 overflows float32 from about 100D (see Section 7).
* **Devices.** CUDA (target), CPU (baseline), and MPS (Apple; float32 only, used for local smoke
  tests; MPS compiles one kernel per tensor shape, so it is not representative of CUDA speed).

## 4. Code map

| File | Content |
|---|---|
| `src/voa_gpu/voa.py` | `BatchedVOA`, `BatchProblem`, operators `child_parent_index`, `antivirus_keep`, memory model |
| `src/voa_gpu/benchmarks.py` | the 16 functions in PyTorch; `BatchObjective` (per-run shifts, chunking, float64 upcast) |
| `src/voa_gpu/device.py` | device/precision selection, synchronised timer, environment report |
| `src/voa_gpu/experiments.py` | dissertation protocol on the GPU, CPU reference runner, scaling study |
| `src/voa_gpu/report.py` | equivalence tests, speed-ups, `REPORT.md` / `summary.csv` |
| `src/voa_gpu/cli.py` | `voa-gpu doctor / run / reference / scaling / report` |

## 5. Evidence that it is the same algorithm

`tests/` (about 200 tests) checks:

* every benchmark against the NumPy reference on random points (float64: relative error < 1e-11);
  domains and optima are identical;
* `child_parent_index` gives exactly the reference's parent order, including budget truncation;
* `antivirus_keep` matches a brute-force transcription of `savoa.operators.antivirus` exactly, and
  agrees with the real operator on the deterministic part (same victims among the worse viruses,
  same number killed); its random choice is uniform;
* exact budgets, reproducibility, independence of runs in a batch, that the reported best point
  really evaluates to the reported value, and shifted instances;
* **distributional equivalence** (`tests/test_equivalence.py`): on 7 functions (10D, 20,000 FEs,
  30 runs each), final error, number of replications and final intensity are compared with the
  reference using Mann–Whitney tests. Replication count and intensity depend on the whole population
  dynamics (replication, antivirus, cap, exploitation rule), so they would show a wrong operator
  even when errors look similar.

Larger checks during development (CPU, float64, 10D, 20,000 FEs): with 300 runs per side
(Sphere and Levy), p ≥ 0.15 for error, replications and intensity; with 1,000 runs per side, the
final intensity on Levy was 21.79 ± 0.21 (reference) vs 22.05 ± 0.22 (p = 0.42), and on Rosenbrock
13.05 ± 0.12 vs 12.93 ± 0.13 (p = 0.67).

## 6. Experimental protocol for the paper

**Quality** (`voa-gpu run`, `voa-gpu reference`, `voa-gpu report`): the dissertation's protocol, the
same for every result set: 16 functions, 30/100/1000D, 1e6/2e6/5e6 FEs, 30 runs, the DoE settings
of Tables 5.2/5.5/5.10, error |F(x) − F(x*)| of the best evaluated point. Optional `--shifted`
instances are identical across implementations: each run's shift is derived exactly as in the
reference harness. Per function: Mann–Whitney U (two-sided, α = 0.05) and Vargha–Delaney A12
against the reference. The expected result is "no significant difference" everywhere; with 16×3
tests a few rejections at α = 0.05 are expected by chance. Use a Holm correction or report them
as such.

**Speed** (`voa-gpu scaling` and the `seconds` of every run):

* time per run = batch wall-clock time / runs in the batch (runs execute concurrently). The timer
  synchronises the device at both ends, and a warm-up run comes first (CUDA context, kernel loading);
* reference time per run = wall-clock time of one original-VOA run (`voa.py`) in one process (NumPy, single
  thread: BLAS threads are set to 1);
* the scaling study varies the dimension (30, 100, 1000) and the number of concurrent runs
  (1 … 128), in float64 and float32, on the GPU and on the CPU (`voa-cpu-*`), and reports seconds per
  run, FEs per second and speed-up over the reference.

Report the GPU model, the driver, the CUDA and PyTorch versions and the CPU model. They are in
every `metadata.json`. Consumer GPUs run float64 at 1/32–1/64 of their float32 rate, while
data-centre GPUs (A100/H100) run it at 1/2. The float64/float32 gap therefore depends on the GPU
and should be discussed together with the precision effects of Section 3.

## 7. Known issues and limitations

* **Schwefel 2.22 at high dimension.** `Σ|x_i| + Π|x_i|`: at random points in [−10, 10]¹⁰⁰⁰ the
  product is about 10¹³⁰⁰, which overflows float64 (and float32 already at about 100D). The reference
  `savoa` raises `FloatingPointError` on it, and its harness aborts. The GPU version raises the same
  error, and its harness records the failing batch in `failures.jsonl` and goes on.
  `scripts/run_paper_experiments.sh` leaves Schwefel 2.22 out at 1000D. The dissertation reports
  1000D values for it, so the original (MATLAB) code must have handled it differently (e.g. log-sum or
  saturating to inf). This needs a decision before the 1000D table is final.
* **Origin bias** of the operator `x ± r·x` (SPECIFICATION.md §3.8) is the same in both
  implementations. It is a property of VOA, not of the port.
* Per-shape kernel compilation makes MPS slow; it does not affect CUDA.

## 8. Next steps

1. Run `scripts/setup_env.sh` and `QUICK=1 scripts/run_paper_experiments.sh` on the GPU machine,
   then the full study.
2. Profile on CUDA (`torch.profiler` or Nsight Systems). Then fuse replication, repair and
   evaluation into one kernel (Triton or a CUDA `RawKernel`) to cut memory traffic. Together with
   `width_multiple > 1`, this also allows `torch.compile` and CUDA graphs, which matter at 30D,
   where kernel-launch latency dominates.
3. Batch across functions as well as runs, and spread batches over several GPUs.
4. Apply the same design to SaVOA (per-virus δ vectors fit the same layout) and to the discrete VOA.
