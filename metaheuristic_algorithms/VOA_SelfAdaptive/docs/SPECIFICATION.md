# Specification: from the dissertation to the code

This document maps every element of SaVOA and VOA, as published in the dissertation
(*Dissertation_v1.1*, Chapters 3 and 5) and in Liang & Cuevas (2016, *Engineering Optimization*),
to the code. It also lists every point where the published text is ambiguous or incomplete, the
choice made here, and why. Anyone replicating or extending the work should read this first.

## 1. Original VOA (`src/savoa/voa.py`)

| Element | Source | Implementation |
|---|---|---|
| Initial population | Sec. 5.3: "fixed to be 50 members" | `VOAConfig.n_initial = 50`, uniform in the domain |
| Classification | Sec. 3.3.2.1 | population sorted ascending; the first `n_strong` are strong |
| Strong replication | Eq. (3-2) `sv = v ± rand()/intensity × v` | `v + sign·U(0,1)/intensity·v`, sign = ±1 with prob. ½, per coordinate |
| Common replication | Eq. (3-3) `cv = v ± rand() × v` | as above with intensity = 1 |
| Growth rates, `n_strong` | Tables 5.2 / 5.5 / 5.10 (per function and dimension) | `reference.VOA_SETTINGS` |
| Infeasible solutions | Liang & Cuevas 2016, Sec. 3.3.2: "discarded and replacements are regenerated" | each out-of-bounds coordinate is redrawn uniformly (`operators.repair_out_of_bounds`) |
| Intensity | Sec. 3.3.3.1: +1 "if the average performance of VOA did not improve" | `intensity += 1` when the pooled population's mean objective is not lower than the previous replication's |
| Antivirus | Eq. (3-1) `amount = rand(0, population − strong_members)`; Sec. 3.3.3.2 | `operators.antivirus`: integer uniform in [0, m − S]; worse-than-average common viruses killed first (worst first), then random better-than-average common viruses; strong never killed |
| Population cap | Sec. 3.3.3.2: > 1000 → reduce to parameter 1 | keep the best `n_initial` |

## 2. SaVOA (`src/savoa/savoa.py`)

Order of operations follows Figure 5.2 exactly:

1. Initialise 2 viruses (one strong, one common), δ-values, S = 1, both growth rates = 1.
2. Replicate strong viruses (`gr_strong` children each) and common viruses (`gr_common` each).
3. Evaluate the new viruses; pool them with their predecessors.
4. Apply the antivirus (same operator as VOA, with the current S).
5. Update the δ-values of the survivors (Eq. 5-6/5-7).
6. Update the number of strong viruses S (Eq. 5-1).
7. If no strong virus is new (ΣV = 0 over the strong portion): update `gr_strong` (Eq. 5-2).
8. If no common virus is new: update `gr_common` (Eq. 5-3).
9. Stop when the FE budget is spent.

| Element | Printed form | Implementation |
|---|---|---|
| Eq. (5-1) | `S^l = ⌈S^l × (1 + (pop^l − pop^{l−1}) / max(pop^{l−1}, pop^l))⌉` | `S ← ⌈S_prev × (1 + Δpop / max)⌉`, clamped to [1, pop]. pop = population **after** the antivirus at replications l and l−1. The right-hand `S^l` is read as `S^{l−1}` (the printed superscript would make the equation circular). |
| Eq. (5-2)/(5-3) | `gr^l = ⌈gr^{l−1} × (1 + killed^l / pop_size^l)⌉` | `pop_size^l` = population **before** the antivirus, as the text says ("the ratio between the amount of viruses killed after and the population before implementing the antivirus"). |
| Flag V | Sec. 5.2.2 | V = 1 if the virus was created in this replication **or** moved between the strong and common portions; otherwise 0. |
| Growth-rate cap | "bounded by a maximum value of 10 … Once the value of 10 is reached the algorithm resets the parameter to 1" | default `growth_reset="next_trigger"`: a rate may reach 10 and is reset to 1 at the next triggered update. This matches Figure 5.4, where rates are seen holding at 10. `growth_reset="immediate"` resets as soon as the new value is ≥ 10 (flowchart read literally). |
| Eq. (5-4)/(5-5) | `x^l = x^{l−1} + δ^{l−1} × N(0,1) × x^{l−1}` | children use the parent's δ; one N(0,1) per coordinate; children inherit the parent's δ vector (Figure 5.1 encoding). |
| Eq. (5-6)/(5-7) | `δ^l = δ^{l−1} + e^{τ·N(0,1) + τ'·N_i(0,1)}`, τ = √(2n), τ' = √(2√n) | **see 3.1** |
| Initial population | "always set to 2" | `n_initial = 2`, `initial_strong = 1` |
| Population cap | not restated for SaVOA | same rule as VOA: > 1000 → keep the best `n_initial` (= 2) |

## 3. Ambiguities and decisions

### 3.1 The δ update (Eq. 5-6/5-7)

As printed, the rule *adds* a strictly positive term each replication, so δ can only grow, and
with τ = √(2n) ≈ 7.7 for n = 30 the added term is typically e^±7.7. The chapter says the
perturbation is "adopted from (Hansen and Ostermeier, 2001; …)". In that literature the rule is
multiplicative (log-normal) with the **reciprocal** learning rates:

    δ ← δ · exp( N(0,1)/√(2n) + N_i(0,1)/√(2√n) )

Both are implemented:

* `delta_update="lognormal"` (**default**): the standard rule above.
* `delta_update="literal"`: Eq. (5-6)/(5-7) exactly as printed.

A third reading (multiplicative, but with τ as printed, without the reciprocal) was also tried
during development. It performed far worse than both on every function (e.g. Sphere 30D error
≈ 7e+03 after 1e6 FEs), so it was not kept.

### 3.2 Initial δ

Not given in the dissertation. `initial_delta = 1.0`. With Eq. (5-4) this makes the first
perturbations comparable in size to VOA's Eq. (3-3) (`± U(0,1) × v`).

### 3.3 Benchmark definitions not given in the dissertation

Appendix I-A gives formulas for Sphere, Rosenbrock, Ackley, Schwefel 2.22, Schwefel 2.26,
Rastrigin, Griewank and Weierstrass; these are implemented exactly. Domains and optimum locations
of all 16 functions come from Table 4.4 / Table 5.3. The remaining definitions are the standard
forms from the sources the chapter cites:

| Function | Definition used | Domain (Table 5.3) | Optimum |
|---|---|---|---|
| Schwefel 2.21 | max_i \|x_i\| | [-100, 100] | 0 at 0 |
| Schwefel 1.2 | Σ_i (Σ_{j≤i} x_j)² | [-10, 10] | 0 at 0 |
| Levy | standard Levy with w_i = 1 + (x_i − 1)/4 | [-20, 10] | 0 at 1 |
| Schaffer | expanded Schaffer F6 (CEC 2005 F14, unshifted), Σ over consecutive pairs with wrap-around | [-100, 200] | 0 at 0 |
| Elliptic | Σ (10⁶)^{(i−1)/(n−1)} x_i² (CEC 2008/2010) | [-100, 100] | 0 at 0 |
| Different powers | √(Σ \|x_i\|^{2 + 4(i−1)/(n−1)}) (CEC 2013 F5) | [-10, 10] | 0 at 0 |
| Drop wave | −(1 + cos(12‖x‖)) / (0.5‖x‖² + 2) | [-100, 100] | −1 at 0 |
| Easom | −(−1)ⁿ Π cos(x_i) · exp(−Σ (x_i − π)²) | [-100, 100] | −1 at π |

**If you still have the original definitions (MATLAB code), check these six against them.** A
different Schaffer or Levy definition would change those rows of the comparison.

### 3.4 Population cap in SaVOA (assumption)

Figure 5.2 has no population-cap step. The text says only that SaVOA "has the same property of a
dynamic population used for the original VOA". This implementation therefore applies VOA's rule:
when the population exceeds 1000 it is cut to the best `n_initial` (= 2) viruses. This is a big
perturbation, and it happens repeatedly in long runs. The alternatives can be tested with
`population_reset_size` and `max_population` (see the sensitivity study in `results/RESULTS.md`).

### 3.5 VOA intensity rule (ambiguity)

"Increase intensity by one if the average performance of VOA did not improve" does not say
*which* population average. Here it is the mean of the pooled population (predecessors and new
viruses, before the antivirus), compared with the previous replication's pooled mean. That
follows the order of Sec. 3.3.3: evaluation and ranking, then the exploitation update, then the antivirus. The pool
contains the far-flung children of common viruses, so the intensity grows quickly (about 100 after
200 replications on Rosenbrock 30D). The 2017 C++ program uses a different rule (best-so-far
average, *or* an unchanged best value), so it cannot settle the question.

### 3.6 Location shifts and Schwefel 2.26

The origin-bias check evaluates `f(x − o)` over the unchanged domain. That is only valid when
f* is the minimum over all of ℝⁿ. Schwefel 2.26 takes values below −418.98·n outside
[−500, 500], so shifting it would make the reported "error" meaningless. Schwefel 2.26 is
therefore excluded from shifted runs (`Benchmark.shift_safe = False`). As a safeguard, `Problem`
raises an error if any evaluated value is below the declared optimum.

### 3.7 Integer arithmetic in Eq. (5-1)–(5-3)

The ceilings are computed exactly in integers (`ceil_div`). Floating point can overshoot an exact
integer, e.g. 7 × (1 + (1 − 7)/7) = 1.0000000000000004, and the ceiling would then give 2
instead of 1.

### 3.8 Things that are intentionally *not* changed

The replication operators of both VOA (Eq. 3-2/3-3) and SaVOA (Eq. 5-4/5-5) are relative to the
current value (`x ± … × x`). That makes the search strongly biased toward x = 0, where 13 of the
16 benchmark optima lie. The code keeps the published operators so that the dissertation is
replicated as published. The experiment harness can additionally run every function with a
random location shift `f(x − o)` (`--shifted`), which measures that bias directly.

## 4. Experimental protocol (`src/savoa/experiments.py`)

* Dimensions and budgets: 30D → 1×10⁶, 100D → 2×10⁶, 1000D → 5×10⁶ FEs (Sec. 5.3).
* 30 independent runs per (algorithm, function, dimension).
* Reported statistic: absolute error |F(x) − F(x*)| of the best solution **evaluated** in the
  run. It is tracked by `Problem`, independently of the optimiser's population.
* FEs are counted by `Problem.evaluate`, and the budget is never exceeded (the last replication is
  truncated to the remaining budget).
* Seeds come from `numpy.random.SeedSequence(base_seed, spawn_key=(algorithm, function, dim,
  run, shifted))`. Every run is independently reproducible.
* The VOA baseline uses the DoE settings of Tables 5.2/5.5/5.10 for each function and dimension.
