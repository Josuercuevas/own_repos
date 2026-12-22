# The discrete Virus Optimization Algorithm (DVOA)

Implementation: `src/dvoa/algorithms/voa.py`. This document describes the algorithm proposed for
publication. It is a new design. It is **not** the method of the dissertation's Chapter 6, whose
replication is in `src/dvoa/chapter6/` and `results/RESULTS.md`; Sec. 5 explains the relation.

## 1. Origin

The Virus Optimization Algorithm (VOA; Liang & Cuevas Juárez, 2016) is a population metaheuristic
for continuous optimisation. Its viruses have these elements:

- **Strong and common viruses.** The best viruses are *strong* and the rest *common*.
- **Replication.** Strong viruses replicate with small steps (Eq. 3-2) and common viruses with
  large steps (Eq. 3-3).
- **Intensity.** It grows when the population stops improving and shrinks the strong viruses'
  steps.
- **Antivirus.** It removes a random number of the worst common viruses (Eq. 3-1).
- **Population limit.** The population is cut back to its initial size when it grows too large.

DVOA keeps these elements. It replaces the continuous formulas with moves on permutations or
assignment vectors, and it adds local search.

## 2. Algorithm

```
input: problem P (random_solution, perturb, local_search, key), budget B, parameters
pop ← { LS(random_solution()) : n_initial times }            # each LS call costs 1 evaluation
intensity ← 1;  stall ← 0;  prev ← +∞
while evaluations < B:
    sort pop by key;  S ← best n_strong viruses (strong);  C ← the rest (common)
    k_s ← max(1, round(kick_strong / intensity))
    for v in S:  repeat growth_strong times:  add LS(perturb(v, k_s))       # exploitation
    for v in C:  repeat growth_common times:  add LS(perturb(v, kick_common)) # exploration
    remove exact duplicates;  sort
    m ← mean key of the n_strong best
    if m < prev: stall ← 0  else: stall ← stall + 1;  intensity ← intensity + 1
    prev ← m
    antivirus: remove r ~ U{0, …, |C|} common viruses, those worse than the mean first (Eq. 3-1)
    if stall ≥ patience:                                      # stagnation restart
        keep only S; refill to n_initial with LS(perturb(best, kick_common))
        intensity ← 1;  stall ← 0;  prev ← +∞
    if |pop| > max_population: keep the best n_initial
return best solution found
```

`perturb(v, k)` applies k random moves of the problem's kick neighbourhood:

| Problem | Move |
|---|---|
| TSP | segment swap (localised double bridge) |
| QAP | exchange of two facilities |
| CVRP, TOP | insert move on the giant tour or token sequence |
| GAP | reassignment of a job to another agent |

`LS` is the problem's deterministic local search. Both are described in the module docstrings of
`src/dvoa/problems/`.

Default parameters (`DVOAConfig`): n_initial 10, n_strong 3, growth_strong 4, growth_common 1,
kick_strong 4, kick_common 8, max_population 40, patience 8. The reported experiments use the
parameters chosen by the tuning procedure of `docs/PROTOCOL.md`.

## 3. Correspondence with the continuous VOA

| VOA (continuous) | DVOA |
|---|---|
| Strong and common viruses by rank | Same |
| Eq. 3-2, step `rand · v / intensity` | `max(1, round(kick_strong / intensity))` random moves |
| Eq. 3-3, step `rand · v` | `kick_common` random moves |
| Intensity +1 when the population average does not improve | +1 when the strong viruses' average does not improve |
| Antivirus, Eq. 3-1 | Same (`chapter6.operators.antivirus`) |
| Population limit → initial size | Same |
| — | Local search on every new virus (memetic) |
| — | Duplicate viruses are kept once |
| — | Stagnation restart |

## 4. Design history (disclosed for transparency)

1. **First version.** It mapped the VOA rules literally: intensity followed the whole
   population's average, and there was no stagnation restart.
   - A small check on QAP showed the intensity increasing in almost every iteration. The
     antivirus keeps changing the population average, so the strong viruses' kick fell to one
     move, which the local search usually undoes.
   - That version performed about like multi-start local search.
   - This check used instances kra30a (a test instance), tai40a and sko49 (tuning instances). No
     parameter or design choice was taken from the kra30a numbers.
2. **Design study** (`scripts/design_study.py`, tuning instances only: tai40a, sko49, nug28,
   rd400, pr264, d10200, A-n60-k9, p1.4.p; 8 runs each). It compared four variants with ILS
   (kick 4 and 12), MA and MLS at the same budget:
   - (a) the literal version;
   - (b) intensity driven by the strong viruses' mean;
   - (c) (b) plus resetting the intensity when the best improves;
   - (d) (b) plus a stagnation restart.

   Variant (d) was best or tied on 7 of the 8 instances. On the GAP instance it was second to
   MA. It was adopted as DVOA.
3. The ablation variants `dvoa-noint`, `dvoa-noav` and `dvoa-nors` measure the contribution of
   the intensity rule, the antivirus and the restart on the test instances.

No change to the algorithm was made after the reported experiments started. If one is ever made,
it must be recorded in the "Changes" section of `docs/PROTOCOL.md` and the experiments rerun.

## 5. Relation to the dissertation (Chapter 6)

Chapter 6 of the dissertation applied the continuous VOA to five discrete problems through five
techniques: SPV, transformation function, Newton method, swap mutation and 1-/2-opt. A faithful
re-implementation (`src/dvoa/chapter6/`) did **not** reproduce Tables 6.1–6.5. Several table
entries are internally inconsistent: see `results/RESULTS.md`.

DVOA as described here differs from Chapter 6 in its representation, moves and local search. Its
results must not be presented as reproducing or confirming Chapter 6. A paper based on this code
should state the relation openly.
