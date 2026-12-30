# VOA-GPU and IPOP-CMA-ES-GPU: design, equivalence and experimental protocol

This document is for readers who know metaheuristics and GPU programming. It covers what VOA
does, how the published text was read where it is ambiguous (Sec. 2), how VOA is mapped to tensors
(Sec. 3–4), why VOA-GPU is the same algorithm (Sec. 5), how the paper's comparison is run (Sec. 6),
what is known to be delicate (Sec. 7), and how the same formulation batches IPOP-CMA-ES, the second
dynamic-population algorithm of the study (Sec. 10). The fixed-population GA, PSO, DE and ABC
(`voa.baselines`, `voa.baselines_gpu`) serve only as the yardstick of the speed comparison. To reproduce the paper's results, follow
[`REPRODUCING.md`](REPRODUCING.md).

Names used everywhere (code, result folders, report, figures):

| Name | Result folder | What it is |
|---|---|---|
| **VOA** | `VOA/` | the original continuous VOA (Dissertation Ch. 3), NumPy, one run per CPU process (`voa.cpu.VOA`) |
| **VOA-GPU** | `VOA-GPU-cuda-float64/` | the batched implementation (`voa.gpu.VOAGPU`) on an NVIDIA GPU, double precision |
| | `VOA-GPU-cuda-float32/` | the same, single precision |
| | `VOA-GPU-cpu-float64/` | the same code on the CPU (optional stage `cpu`, not part of the paper's run). It separates the gain of restructuring the algorithm from the gain of the GPU |
| **IPOP-CMA-ES** | `IPOP-CMA-ES/` | CMA-ES with restarts and increasing population (Auger & Hansen 2005), NumPy, one run per CPU process (`voa.ipop.IPOPCMAES`) |
| **IPOP-CMA-ES-GPU** | `IPOP-CMA-ES-GPU-cuda-float64/` | its batched implementation (`voa.ipop_gpu.IPOPGPU`), double precision |

"VOA" always means the original continuous VOA as published, never the self-adaptive variant.

## 1. The algorithm

![One run of VOA](diagrams/voa_flowchart.png)

*Figure 1. One run of VOA; the numbers are the steps below.*


One replication of VOA on a population sorted best-first (`voa/cpu.py`, steps 1–7):

1. **Classify**: the first `s = min(n_strong, P)` viruses are strong, the rest common.
2. **Replicate**: each strong virus has `gs` children `v ± U(0,1)/intensity · v` (Eq. 3-2), each
   common virus `gc` children `v ± U(0,1) · v` (Eq. 3-3). The sign and U(0,1) are drawn per coordinate.
3. **Repair**: coordinates outside the domain are redrawn uniformly.
4. **Evaluate** the children, pool them with their parents, sort the pool best-first.
5. **Exploitation**: `intensity += 1` if the pool's mean objective did not improve on the
   previous replication's.
6. **Antivirus** (Eq. 3-1): kill `amount ~ U{0, …, m − s}` common viruses. Worse-than-average ones
   die first, worst first; then random better-than-average ones. Strong viruses are never killed.
7. **Population cap**: above `max_population` (1000), keep the best `n_initial` (50).

The run stops when the budget of function evaluations (FEs) is spent; the last replication is cut
to the budget. The tuned `n_strong`, `gs` and `gc` per function and dimension come from the
dissertation's DoE (Tables 5.2/5.5/5.10, `voa.config.DOE_SETTINGS`).

## 2. Reading of the published text

* **Intensity rule.** "Increase intensity if the average performance did not improve" does not say
  which average. It is taken as the mean of the pooled population (parents and children, before
  the antivirus), compared with the previous replication's. This follows the order of
  Sec. 3.3.3: rank, then exploitation, then antivirus.
* **Infeasible solutions** are "discarded and replacements regenerated" (Liang & Cuevas 2016):
  each out-of-bounds coordinate is redrawn uniformly in the domain.
* **Benchmarks.** Appendix I-A gives Sphere, Rosenbrock, Ackley, Schwefel 2.22/2.26, Rastrigin,
  Griewank and Weierstrass, implemented exactly. The other eight use the standard definitions from
  the sources the chapter cites. Schwefel 2.21 is max|xᵢ|; Schwefel 1.2 is Σ(Σⱼ≤ᵢ xⱼ)²; Levy is the
  standard form with wᵢ = 1 + (xᵢ−1)/4; Schaffer is the expanded F6 with wrap-around; Elliptic is
  CEC 2008; Different powers is CEC 2013 F5; Drop wave is the n-dimensional form; Easom is
  −(−1)ⁿ Π cos xᵢ · exp(−Σ(xᵢ−π)²). Domains and optima come from Tables 4.4/5.3. These are marked
  `assumed=True` in `voa.benchmarks`. If the original MATLAB definitions differ, those rows change.
* **Origin bias.** The operator `x ± r·x` is relative to the current value. The search is
  therefore pulled toward x = 0, where 13 of the 16 optima lie. It is kept as published. The
  `--shifted` protocol (`f(x − o)` with a random `o` per run) measures the bias. Schwefel 2.26 is
  left out of shifted runs, because its declared optimum is not the minimum over ℝⁿ.

## 3. Mapping VOA to tensors

`R` runs advance together. Run `r` lives in row `r` of

* `X` (R, W, n): positions, sorted best-first;
* `F` (R, W): objective values. Slots beyond the run's population `P[r]` are padding, marked
  **NaN**. NaN sorts after every number, +inf included, so +inf stays a legal worst value (Sec. 7.1).

| Step | VOA (one run) | VOA-GPU (R runs) |
|---|---|---|
| classify | first `s` of the sorted population | per-run `s[r]` |
| replicate | `parents = vstack(repeat(X[:s], gs), repeat(X[s:], gc))` | `child_parent_index`: the same parent order, computed with integer arithmetic for every child slot |
| noise | `v + sign·U(0,1)·scale·v` | `v·(1 + scale·(1 − 2U))`, `1 − 2U ∈ (−1, 1]` |
| budget | children cut to the remaining FEs | `n_children[r] ≤ remaining[r]`; later slots are padding |
| repair | redraw infeasible coordinates | same, elementwise `where` |
| evaluate | `Problem.evaluate` | only valid children are gathered and evaluated, in chunks of ≤ 2²⁶ scalars |
| pool + rank | `vstack`, stable `argsort` | `cat`, row-wise stable `argsort` |
| exploitation | intensity + 1 if the pool mean did not improve | same, per run |
| antivirus | `antivirus(F, s, rng)` | `antivirus_keep`: the same rule for all runs in parallel |
| cap | > 1000 → best 50 | same |
| stop | budget spent | per run; a finished run stays in the batch with zero children |

![Batched layout](diagrams/gpu_layout.png)

*Figure 2. The padded population of R runs (left) and the child-to-parent map computed for all offspring slots at once (right).*

### 3.1 Same distributions, different random numbers

VOA-GPU draws its random numbers differently from VOA, so runs cannot match one-to-one. Every
random quantity still has the same distribution:

* `sign·U(0,1)` with a fair independent sign is U(−1, 1), like `1 − 2U`. The form `1 − 2U` is
  used rather than `2U − 1` because it can never be exactly 0. A zero child coordinate times
  an infinite value gives NaN in Schwefel 2.22 (Sec. 7.1).
* A uniform choice of `k` items without replacement is the `k` smallest of i.i.d. U(0,1) keys
  (Figure 3).
* `amount = ⌊U·(m − s + 1)⌋` is uniform on {0, …, m − s} (clamped against rounding up).
* `v + a·v = v·(1 + a)` up to one rounding.

![Antivirus rule](diagrams/antivirus.png)

*Figure 3. The antivirus of one run: the worse-than-mean common viruses die first, worst first; if more must die, the better ones with the smallest random keys follow.*

All runs of a batch share one Philox stream, so a run's numbers depend on its batch. Batches are
fixed by (function, dimension, first run, batch size), and each batch seed is derived from the base
seed. The same batch on the same hardware and software reproduces bit-for-bit.

## 4. GPU design

![One replication of VOA-GPU](diagrams/gpu_replication.png)

*Figure 4. One replication of VOA-GPU for all R runs: eight tensor steps and a single device→host transfer.*


* **Two levels of parallelism**: viruses × coordinates within a run, and runs within a batch. A
  single VOA run at 30D (≤ 1000 viruses) cannot fill a GPU. Batching the 30 runs of the protocol
  is what makes the GPU pay off at low dimension.
* **One device→host synchronisation per replication.** The host needs only the widths of the next
  tensors (largest population, largest offspring, total offspring) and an error flag, fetched in
  one transfer. Valid children are a prefix of each row, so their flat indices come from
  `searchsorted` over a cumulative sum. `nonzero`, which synchronises implicitly, is never used.
* **One gather per compaction.** The sort permutation and the survivor permutation are composed
  first, so the (R, W + C, n) pool is read once.
* **Memory**: about six (R, W + C, n) buffers at the widest replication, which is ≈ 412 MiB per run
  at 1000D in float64 with growth rate 8. `voa-gpu gpu` shrinks the batch to fit 60 % of the free
  GPU memory.
* **Precision**: float64 is the default and VOA's precision. float32 is the speed mode:
  - error floors are about 1e-7 relative instead of 1e-16;
  - Weierstrass is always evaluated in float64. Its term `cos(2π·3²⁰·(x + 0.5))` has arguments
    near 10¹⁰, which float32 cannot resolve. MPS has no float64, so Weierstrass is refused there.
* **Devices**: CUDA is the target. The CPU gives the restructuring-only result; use
  `--workers` single-thread processes there. MPS is for local smoke tests only: it compiles a
  kernel per tensor shape, so its timings say nothing about CUDA.

### 4.1 Code map

![Modules and data flow](diagrams/architecture.png)

*Figure 5. Modules of the `voa` package and the data flow of a study.*

| File | Content |
|---|---|
| `config.py` | `VOAConfig`; budgets `MAX_FES`; `DOE_SETTINGS`; dissertation results `DISSERTATION_VOA` |
| `benchmarks.py` | the 16 functions, written once for NumPy and PyTorch; `Benchmark` (domain, optimum, flags) |
| `result.py` | `RunResult`, FE checkpoints of the convergence trace |
| `cpu.py` | VOA: `Problem` (budget, best tracking), `repair_out_of_bounds`, `antivirus`, `VOA` |
| `gpu.py` | VOA-GPU: `BatchProblem`, `child_parent_index`, `antivirus_keep`, memory model, `VOAGPU`, `optimize` |
| `ipop.py` | IPOP-CMA-ES: `IPOPConfig`, `mirror` (box handling), `strategy_parameters`, `IPOPCMAES` |
| `ipop_gpu.py` | IPOP-CMA-ES-GPU: `IPOPGPU` (ragged λ, per-run strategy parameters, batched `eigh`) |
| `baselines.py` | GA, PSO, DE, ABC (NumPy) and their configurations; the module docstring specifies both versions |
| `baselines_gpu.py` | `GAGPU`, `PSOGPU`, `DEGPU`, `ABCGPU`: the same operators on `(R, N, n)` tensors, all runs in lock-step |
| `device.py` | device and precision selection, synchronised timer, environment report |
| `experiments.py` | resumable runners `run_voa`, `run_gpu`, `run_scaling` (`algorithm` = voa, ipop, ga, pso, de or abc); seeds and shifts |
| `analysis.py` | Mann–Whitney, Holm, A12; `REPORT.md`, `summary.csv`; each set against its reference (`reference_of`); the speed summary of `speed/` (`speed_summary.csv`) |
| `figures.py` | convergence, error distributions, speed-up |
| `cli.py` | `voa-gpu doctor / voa / gpu / scaling / report / figures` |

## 5. Evidence that VOA-GPU is VOA

`tests/`:

* `test_benchmarks.py`: the 16 functions are frozen against reference values (48 cases); the
  NumPy and PyTorch paths agree to 1e-11 in float64; the optima are correct.
* `test_cpu.py`: VOA reproduces 33 frozen runs bit-for-bit (all functions at 10D and 30D, plus
  Schwefel 2.22 at 1000D). Any change to VOA's behaviour fails this test.
* `test_gpu.py`: `child_parent_index` reproduces VOA's parent layout, budget cuts included.
  `antivirus_keep` matches a brute-force transcription of the rule exactly, kills the same viruses
  as VOA's `antivirus` where that is deterministic, and chooses uniformly where it is random. Also
  checked: exact budgets, reproducibility, independent runs in a batch, the reported best point
  evaluates to the reported value, the population cap, shifted instances, and every device.
* `test_equivalence.py` (`pytest -m slow`): for 7 functions (10D, 20,000 FEs, 30 runs per side),
  the distributions of final error, number of replications and final intensity of VOA-GPU and VOA
  are compared with Mann–Whitney tests. Replications and intensity summarise the whole population
  dynamics, so they would expose a wrong operator even where the errors look alike. On a GPU, the
  test also compares CUDA with the CPU.

* `test_ipop.py`: the default CMA-ES parameters; the batched per-run parameters equal the
  reference's for several λ in one batch (to 1e-14); budgets, restarts and λ doubling; the
  mirroring map; a function that projection makes flat is solved with mirroring; the mean stays
  in the box on a shifted problem; ragged λ in one batch; batched and reference final errors have
  the same distribution.
* `test_baselines.py`: GA, PSO, DE and ABC, reference against batched: exact budgets and
  reproducibility, the distinct random indices of DE and ABC, the first-per-group selection, and the
  distributions of the final errors.
* `test_experiments.py`: the pipeline: batching, seeding, shifted instances, resuming, report,
  figures and the command line. `test_speed_summary.py`: the speed summary of `REPORT.md`.

During development, with 300 and 1,000 runs per side, no difference was found (p ≥ 0.15 on
every quantity). The full protocol is the final evidence: no float64 case of either algorithm
differs (Sec. 6).

## 6. Protocol for the paper

**Quality.** The dissertation's protocol for every result set: 16 functions; 30/100/1000D with
10⁶ / 2×10⁶ / 5×10⁶ FEs; 30 runs; DoE settings. The error is |f(x_best) − f*| of the best
evaluated point. Per function and dimension (`analysis.py`):

* errors are floored at 1e-8 (the CEC convention) before testing, so differences below solver
  precision (1e-15 vs 1e-30) don't count as significant;
* two-sided Mann–Whitney U against VOA, Holm-corrected over the functions of a result set,
  α = 0.05;
* Vargha–Delaney A12 with its magnitude (negligible/small/medium/large);
* the ratio of replication counts, which checks the population dynamics as well as the errors.

The expected verdict is "=" (no significant difference) everywhere. The `shifted` stage repeats
30D on random shifts, identical for both algorithms (Sec. 2). IPOP-CMA-ES-GPU is tested against
IPOP-CMA-ES the same way (30D, 30D shifted, 100D; not 1000D, where full-covariance CMA-ES is a
different regime); GA-GPU, PSO-GPU, DE-GPU and ABC-GPU against their references the same way (`baselines`
stage). Different algorithms are compared only by speed (`speed` stage). The paper adds
equivalence tests (TOST on A12 with a margin of 0.14, bootstrap CIs, aggregate A12); they are
computed from `runs.jsonl` by the paper's `scripts/make_assets.py`.

**Speed** (`seconds` of every run, and `voa-gpu scaling`):

* VOA time per run = wall time of one run in one single-threaded process;
* VOA-GPU time per run = batch wall time / runs in the batch. The timer synchronises the device,
  and a warm-up run comes first;
* the scaling study varies dimension (30/100/1000), batch size (1 … 256), precision and device,
  and reports seconds per run and the speed-up over the reference.

Every `metadata.json` records the GPU, driver, CUDA, PyTorch and CPU, so report them. Consumer
GPUs run float64 at 1/32–1/64 of float32 speed, while A100/H100 run it at 1/2. The float64/float32
gap therefore depends on the card.

## 7. Known issues and their handling

### 7.1 Schwefel 2.22 overflows at high dimension

`Σ|xᵢ| + Π|xᵢ|` at a random point of [−10, 10]¹⁰⁰⁰ has a product near 10¹³⁰⁰, beyond float64
(float32 overflows from about 100D). Both implementations treat **+inf as a legitimate worst
value**: such viruses sort last and die first, and the search continues as soon as finite points
appear (within the first replications). Only NaN and −inf are errors. Two details make this
safe: the product is defined as 0 when any |xᵢ| = 0 (otherwise 0·inf = NaN), and the noise
`1 − 2U` never yields an exact 0 (Sec. 3.1). With this, Schwefel 2.22 runs in every dimension,
in both algorithms and both precisions.

### 7.2 Others

* The dissertation's 1000D Ackley standard deviation reads 8.0825e+10, almost certainly a
  transcription error for 8.0825e-10. It is kept as printed in `config.DISSERTATION_VOA`.
* On shifted instances neither VOA nor VOA-GPU finds the moved optimum of several functions.
  This is the origin bias of Sec. 2, a property of VOA rather than of the port, and the same for
  both.

## 8. Diagrams

The figures are TikZ sources in `docs/diagrams/*.tex` (shared style in `style.tex`); the PDFs
and PNGs next to them are generated by `docs/diagrams/build.sh` and are also used by the paper.

## 9. Future work

1. Fused kernels or CUDA graphs: at 30D the cost is the fixed cost per iteration (kernel launches,
   one synchronisation). `width_multiple > 1` reduces the number of distinct shapes, which enables
   CUDA graphs and `torch.compile`.
2. Group runs by population size to reduce the padding of IPOP-CMA-ES-GPU batches.
3. Batch across functions as well as runs, and spread batches over several GPUs.

## 10. IPOP-CMA-ES-GPU: the same formulation for a second algorithm

IPOP-CMA-ES (`ipop.py`, docstring = specification) is CMA-ES with Hansen's default parameters
(λ₀ = 4 + ⌊3 ln n⌋, μ = ⌊λ/2⌋, log weights, CSA, rank-one + rank-μ updates, `eigh` every
generation) and the IPOP restart rule: when a restart criterion fires, the run restarts from a
uniformly random mean with σ₀ = 0.3 (u − ℓ) and **λ doubles**. The restart criteria are those of
Auger & Hansen (CEC 2005): EqualFunVals and TolFun over a window of 10 + ⌈30n/λ⌉ generations, TolX
(on σ·p_c and σ·√diag C), NoEffectAxis, NoEffectCoord and ConditionCov (10¹⁴), plus a divergence
guard.

**Box constraints by mirroring.** The strategy works in Rⁿ; a sample is evaluated at its mirror
image `T(x) = ℓ + w − |((x − ℓ) mod 2w) − w|` (w = u − ℓ), and the update uses the unmodified
sample. Projection (clipping) was rejected: with σ₀ = 0.3 w most coordinates of most samples leave
the box at 100D, and on `max_i |x_i|` (Schwefel 2.21) the clipped landscape is flat.

**Why the batch is ragged.** Runs restart at different generations, so after k more restarts one
run has a 2ᵏ times larger λ than another. The batched version reuses VOA-GPU's three ingredients:

* padded samples (R, Λ, n) with Λ = max λ_r; per-run weights (R, Λ), zero beyond μ_r, and per-run
  learning rates, so padding never enters a sum;
* the first v_r = min(λ_r, remaining FEs) samples of every run are evaluated through a prefix sum
  and `searchsorted`, as VOA-GPU's children;
* one device→host transfer per generation (Λ, total samples, NaN flag); the R
  eigendecompositions are one batched `torch.linalg.eigh`; the history needed by EqualFunVals and
  TolFun is an (R, W₀) ring buffer.

The batch records its **fill ratio** (real samples / padded slots, `batch_fill` in `runs.jsonl`),
which measures the cost of raggedness. On the A100 the fill ratio ranged from 0.02 to 0.97
(median 0.55).
