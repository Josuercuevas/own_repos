# DVOA replication results (version 0.1.0)

This file summarises a full run of `scripts/run_experiments.sh` with version 0.1.0 of this code. The detailed reports, with one row per method and instance, are:

- [`100k/REPORT.md`](100k/REPORT.md): 100,000 function evaluations per run. Per-configuration statistics are in [`100k/summary.csv`](100k/summary.csv).
- [`1M/REPORT.md`](1M/REPORT.md): 1,000,000 function evaluations per run. Per-configuration statistics are in [`1M/summary.csv`](1M/summary.csv).

The settings used for each invocation (software versions, command, seed, VOA configuration) are in each folder's `metadata.json`. The raw runs (`runs.jsonl`) are not tracked by git. They are produced again exactly by re-running the script with the same seed (see [Reproducing](#reproducing)).

**Read this first.** Chapter 6 of the dissertation does not give:

- the instances used;
- the evaluation budget;
- the VOA parameters;
- how a permutation is decoded into a CVRP, GAP or TOP solution.

This code fills those gaps with documented choices ([`docs/SPECIFICATION.md`](../docs/SPECIFICATION.md), Sections 3–5). The instances compared below are **inferred** from the reported values (`dvoa.reference.CANDIDATES`). The comparison is therefore a test of whether the published numbers can be reproduced under these reasonable assumptions. It is not a test of the original MATLAB code.

The code was **not** tuned to approach the published numbers. All settings were fixed before the experiments were run.

## 1. Setup

| Item | Value |
|---|---|
| Runs | 50 per method × instance (as in the dissertation) |
| Budget | 100,000 and 1,000,000 function evaluations per run (the dissertation does not state a budget) |
| VOA | 50 initial viruses, 10 strong, growth rates 8 / 2, population cap 1000 (SPECIFICATION Sec. 5) |
| Distances | Real-valued Euclidean (ATT pseudo-Euclidean for att48). The dissertation reports non-integer TSP and CVRP lengths. |
| Seeds | base seed 20261222; each run's seed is derived from (method, instance, run) |
| Instances | TSP: bier127, att48, berlin52, eil76, a280. CVRP: A-n32-k5, A-n46-k7, A-n53-k7, A-n61-k9, A-n65-k9. QAP: had12, had16, had20, kra30b, kra30a. GAP: c515-1, c530-1, c525-2, c848-1, c1060-1. TOP: not identified, so not compared. |
| Exclusions | `tf` at 1M was not run on a280 or bier127. Its n×n genotype needs about 40 min and 6.5 GB per run. |

All 13,900 runs ended normally. None produced a value better than a proven optimum, which the evaluator checks on every evaluation.

## 2. Comparison with Tables 6.1–6.5

Each cell below gives the relative difference between this code's average and the dissertation's average across the 5 inferred instances: the range and the median. A positive value means this code is worse.

**1,000,000 evaluations**

| Method | TSP | CVRP | QAP | GAP |
|---|---|---|---|---|
| spv (T6.1) | +101 … +687 % (median +146) | +47 … +90 % (+71) | −4 … +13 % (−2) | +5 … +19 % (+13) |
| tf (T6.2) | +151 … +217 % (+163)\* | +62 … +125 % (+100) | −1 … +16 % (0) | +3 … +11 % (+6) |
| newton (T6.3) | +57 … +405 % (+153) | +45 … +78 % (+64) | +5 … +33 % (+8) | +12 … +20 % (+15) |
| swap (T6.4) | +32 … +700 % (+46) | +19 … +30 % (+24) | −2 … +2 % (0) | +3 … +12 % (+6) |
| opt (T6.5) | +2 … +81 % (+5) | +10 … +23 % (+19) | −1 … +10 % (0) | +3 … +12 % (+6) |

\* Only 3 of the 5 TSP instances.

At 100,000 evaluations the numbers are the same or worse; see `100k/REPORT.md`. Across both budgets, 7 of the roughly 100 comparable cells match (within 1 %) and 10–11 are close (within 5 %). All the matches are QAP cells.

### What reproduces and what does not

- **QAP: largely reproduced.** On had12/16/20 every method except Newton reaches or nearly reaches the optimum. This code's averages are within a few percent of the dissertation's, and often better. On kra30a/b this code is somewhat worse.
- **TSP: not reproduced.**
  - SPV, TF and Newton stay 100–700 % above the published averages at either budget.
  - The dissertation reports SPV within 6–10 % and TF within 2 % of the optimum. In this code these encodings stall early: SPV's result barely changes between 100k and 1M evaluations.
  - The opt method (the dissertation's own "1-opt/2-opt") comes closest: att48 differs by +2.1 %, while bier127 and a280 remain far off.
- **CVRP: not reproduced.** Every method is 10–125 % worse.
- **GAP: not reproducible on the candidate instances, by construction.** The dissertation's GAP values exceed the proven maximum of every candidate instance (Section 3). Either the instances are different or the reported values are not objective values. This code's results are, as they must be, below the maximum: about 3–9 % under it.
  - All methods converge to almost the same value on each instance, for example 638 on c530-1. This points to a ceiling of the greedy ratio decoder (SPECIFICATION Sec. 3), not of VOA. Another decoder could do better. Any such decoder is a design choice and must be reported as one.
- **TOP: not compared.** The instances could not be identified from the published values.

### Possible reasons for the TSP/CVRP gap (not verified)

1. **Budget.** The original budget is unknown. Going from 100k to 1M improves swap and opt markedly but leaves SPV, TF and Newton almost unchanged, so the budget alone does not explain the gap.
2. **Undocumented details of the original code.** Examples are local search, a different decoder, a different replication formula, or elitism. Chapter 6 does not describe any of these.
3. **Different instances.** Some TSP candidates have only low or medium confidence. However:
   - bier127's reported value is exactly its optimum (118,282) for SPV and TF in all 50 runs (avg = min = max);
   - the same encodings are up to 10 % above the optimum on the smaller instances.

   Reaching the exact optimum in every run on the larger instance, but not on the smaller ones, is unusual and should be checked against the original output files.

## 3. Internal consistency of the published tables

These checks use only the published numbers; no runs are involved. The full list is in the last section of either REPORT.md (`dvoa-experiment audit` prints it).

| Severity | Count | Meaning |
|---|---|---|
| impossible | 4 | The average lies outside [min, max] in the same row: Table 6.3 Newton CVRP inst. 5 and QAP inst. 1; Table 6.5 opt CVRP inst. 2 and 3. |
| impossible-if-standard | 60 | Single-run best or worst values are not integers for QAP, GAP and TOP, whose objective values are integers on the standard benchmark files. |
| impossible-if-candidate | 22 | GAP values above the proven maximum of the inferred instance. |
| check | 3 | TSP/CVRP minimum below the optimum. This is expected when the optimum uses rounded distances and the table uses real ones. |

Other observations:

- The caption of Table 6.5 says "Smallest position value". The table actually reports the 1-opt/2-opt method.
- Several figure captions in Figs. 6.4–6.10 are copied from one figure to the next.

These may be transcription or formatting errors rather than signs of anything worse. The integer issue could also come from a different objective scaling or from noise added in post-processing. Only the original MATLAB code and output files can settle these questions.

## 4. Variants that are not in the dissertation

SPECIFICATION Sec. 2 documents two flaws in the methods as written:

- The "1-opt" move is a rotation, which leaves a closed TSP tour unchanged.
- The Newton encoding with constant masses reaches only O(n⁴) of the n! permutations.

Two variants correct these flaws. They are reported separately and never mixed into the dissertation comparison.

| Variant | Effect (1M evaluations, average gap to best known) |
|---|---|
| `opt-corrected` (insert + 2-opt reversal) | Better than `opt` on every TSP/CVRP instance except a280. Examples: att48 1.6 % vs 3.4 %, A-n65-k9 15.5 % vs 26.0 %. |
| `newton-mass` (masses evolved too) | Better than `newton` on all CVRP and QAP instances and on 3 of the 5 TSP instances (worse on bier127 and a280). Still far behind swap and opt. |

## 5. Run times (this machine)

Apple-silicon Mac, 13 worker processes, Python 3.9.6, NumPy 2.0.2.

- 100k grid: about 5.6 CPU-hours, of which TF took 4.9.
- 1M grid: about 22 CPU-hours, of which TF took 15.

## Reproducing

```bash
pip install -e .
scripts/run_experiments.sh 13      # 13 worker processes; takes several hours
```

Each run's seed depends only on the base seed, method, instance and run number. Re-running gives bit-identical values on the same platform with the same NumPy version. Other platforms may differ in the last bits of floating-point sums.

## Open questions for the author

1. Is the original MATLAB code for Chapter 6 available, together with its output files?
2. Which 5 instances per problem were used, and what evaluation budget?
3. How were CVRP, GAP and TOP solutions decoded from permutations?
4. Do the GAP values come from a maximisation (OR-Library gap1–12) or a minimisation instance set?
