# The discrete Virus Optimization Algorithm (DVOA)

Implementation: `src/dvoa/algorithms/voa.py`. DVOA extends the continuous Virus Optimization
Algorithm (VOA; Liang & Cuevas Juárez, 2016) to discrete permutation and assignment problems,
keeping VOA's search mechanisms (Sec. 3). Section 4 records how the design was reached.

## 1. Origin

The Virus Optimization Algorithm (VOA; Liang & Cuevas Juárez, 2016) is a population metaheuristic
for continuous optimisation. Its viruses have these elements:

- **Strong and common viruses.** The best viruses are *strong* and the rest *common*.
- **Replication.** Strong viruses replicate with small steps and common viruses with large
  steps.
- **Intensity.** It grows when the population stops improving and shrinks the strong viruses'
  steps.
- **Antivirus.** It removes a random number of the worst common viruses.
- **Population limit.** The population is cut back to its initial size when it grows too large.

DVOA keeps these elements. It replaces the continuous formulas with moves on permutations or
assignment vectors, and it improves every new virus by local search (a memetic algorithm).

## 2. Algorithm

```
input: problem P (random_solution, perturb, local_search, key), budget B, parameters
pop ← { LS(random_solution()) : n_initial times }            # each LS call costs 1 evaluation
intensity ← 1;  stall ← 0;  prev ← +∞;  floor(v) ← 1 for every virus v
while evaluations < B:
    rank pop by key, the newest virus first among equal keys       # plateau drift
    S ← best n_strong viruses (strong);  C ← the rest (common)
    k ← round(kick_strong / intensity)                             # VOA's intensity rule
    for v in S:  repeat growth_strong times:
        w ← LS(perturb(v, max(k, floor(v))))
        if w = v: floor(v) ← floor(v) + 1                          # basin floor
        add w
    for v in C:  repeat growth_common times:  add LS(perturb(v, kick_common))
    remove exact duplicates;  rank
    m ← mean key of the n_strong best
    if m < prev: stall ← 0  else: stall ← stall + 1;  intensity ← intensity + 1
    prev ← m
    antivirus: remove r common viruses, those worse than the mean first
               r ~ U{0, …, |C|} (VOA) or r ~ U{0, …, |C worse than the mean|}
    if stall ≥ patience:                                      # stagnation restart
        keep only S; refill to n_initial with LS(perturb(best, kick_common))
        intensity ← 1;  stall ← 0;  prev ← +∞
    if |pop| > max_population: keep the best n_initial
return best solution found
```

Two rules adapt VOA to a search space where every virus is a local optimum:

- **Basin floor.** VOA's intensity rule shrinks the strong viruses' step while the search
  stagnates. In the discrete setting the smallest steps are undone by the local search: the
  offspring falls back into its parent's basin, the local search returns the parent itself, and
  the evaluation is wasted. Each strong virus therefore keeps a minimum step, raised by one move
  every time one of its offspring falls back. The intensity rule still shrinks the step down to
  that floor. The floor is capped at `kick_common`.
- **Plateau drift.** Among viruses of equal quality the newest ranks first, so an equally good
  new virus takes its parent's place among the strong viruses. The search can then move across
  plateaus of equal objective value, as iterated local search does when it accepts equal moves.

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
kick_strong 4, kick_common 8, max_population 40, patience 8, antivirus "voa", basin floor on,
plateau drift on. The reported experiments use the kick strengths and antivirus chosen by the
tuning procedure of `docs/PROTOCOL.md`, Sec. 5.

## 3. Correspondence with the continuous VOA

| VOA (continuous) | DVOA |
|---|---|
| Strong and common viruses by rank | Same |
| Strong replication, step `rand · v / intensity` | `max(floor, round(kick_strong / intensity))` random moves |
| Common replication, step `rand · v` | `kick_common` random moves |
| Intensity +1 when the population average does not improve | +1 when the strong viruses' average does not improve |
| Antivirus | Same (`voa.antivirus`); optionally restricted to below-average viruses |
| Population limit → initial size | Same |
| — | Local search on every new virus (memetic) |
| — | Duplicate viruses are kept once; equal viruses: newest first |
| — | Stagnation restart |

## 4. Design history

The design was reached in three steps. Every design decision used only the tuning instances
(`dvoa.bench.suites.TUNING`), except where stated. All numbers below are in
`results/development/`.

### 4.1 First version (v0 → v1)

- **v0** mapped the VOA rules literally: intensity followed the whole population's average, and
  there was no restart. A small check on QAP showed the intensity increasing in almost every
  iteration, and that version performed about like multi-start local search. The check used
  kra30a (a test instance), tai40a and sko49 (tuning instances); no parameter or design choice
  was taken from the kra30a numbers.
- A **design study** on tuning instances (`scripts/development/design_study_v0.py`, results in
  `results/development/design_study_v0.txt`, 8 runs each) compared four variants. The variant
  with intensity driven by the strong viruses' mean and a stagnation restart was the best
  overall and became **v1** (`dvoa-v1`).

### 4.2 Development run of v1

v1 was tuned (12 configurations, `results/development/tuning/`) and run on the 426 test
instances, 30 runs each (`results/development/main/REPORT.md`):

- It beat multi-start local search on 302 instances and lost on 6 (Mann–Whitney, Holm).
- It ranked behind ILS on all five problems and behind MA on TSP, QAP and GAP. Average ranks
  among DVOA, ILS, MA and MLS: TSP 2.52 (ILS 1.59), CVRP 2.05 (ILS 1.39), QAP 2.81 (ILS 1.78),
  GAP 2.40 (MA 1.78), TOP 2.35 (ILS 1.48).
- Its ablations showed the restart helping on QAP, GAP and TOP, the antivirus hurting on QAP and
  TOP, and the intensity rule helping on CVRP but hurting on GAP.

### 4.3 Diagnosis (tuning instances)

Two instrumented re-implementations of v1 (`scripts/development/diag_*.py`) counted, on the
tuning instances, where the evaluations go and which ones improve:

- **Budget by virus class** (`results/development/screening/diag_sources.txt`). Strong viruses
  receive 54–68% of the evaluations, common viruses 28–44%. On TSP, CVRP and GAP the common
  viruses produce only 1–8% of the improvement of the best solution; on QAP and TOP they produce
  27–30%.
- **Strong changes by size** (`results/development/screening/diag_kicks.txt`). Because the
  intensity grows during every stall, 59–79% of the strong offspring are made with a single
  kick move. On QAP, GAP and TOP, 96–100% of those offspring are returned to their parent by the
  local search, a wasted evaluation. On TSP and CVRP they improve their parent 2.5 to 24 times less
  often than offspring of the tuned kick size.
- **Tuning asymmetry.** The v1 grid limited the strong change to at most 4 moves, while ILS could
  choose kicks of up to 16 and did so on QAP and TOP.

### 4.4 Screening (tuning instances, 10 runs, base seed 20261224)

Three rounds compared variants of v1 with the tuned ILS and MA
(`results/development/screening/screen{1,2,3}.txt`; average rank over the 18 tuning
instances among the eight algorithms listed, 1 = best):

| Variant | Average rank |
|---|---|
| ILS | 2.94 |
| MA | 4.03 |
| basin floor + plateau drift + strong change ×2, no antivirus | 4.11 |
| basin floor + plateau drift + strong change ×2 | 4.39 |
| basin floor + strong change ×2 | 4.78 |
| plateau drift, intensity off, ILS's kick | 4.89 |
| plateau drift only | 5.36 |
| v1 | 5.50 |

- An adaptive split of the offspring between strong and common viruses (round 1) did not improve
  on v1 and was removed.
- The basin floor removed the wasted evaluations and helped most on GAP; plateau drift helped on
  CVRP and QAP in combination with it.
- Removing the antivirus gave a small further gain (4.11 against 4.39 with 10 runs). The
  antivirus is kept as part of VOA, and the tuning chooses per problem between VOA's antivirus
  and the milder one that removes only below-average viruses.

### 4.5 Final version

The design was frozen on 2026-12-23 with the basin floor and plateau drift (Sec. 2), and with a
tuning grid that offers DVOA the same six kick strengths as ILS (`docs/PROTOCOL.md`, Sec. 5).
The final evaluation compares it with ILS, MA and MLS on the test suite and on a held-out suite
never used during development, and measures each component with the variants `dvoa-v1`,
`dvoa-nobasin`, `dvoa-nodrift`, `dvoa-noint`, `dvoa-noav` and `dvoa-nors`.

Any later change to the algorithm must be recorded in the "Changes" section of
`docs/PROTOCOL.md`, and the experiments must be rerun.
