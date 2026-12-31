# The discrete Virus Optimization Algorithm (DVOA)

Implementation: `src/dvoa/algorithms/voa.py`. DVOA extends the continuous Virus Optimization
Algorithm (VOA; Liang & Cuevas Juárez, 2016) to discrete permutation, assignment and selection
problems. It keeps VOA's mechanisms (Sec. 4), translates them to a search space of local
optima, and adds the two mechanisms a virus population needs in that space: co-infection
(recombination between viruses) and an immune system that keeps the population diverse.

## 1. Origin

VOA is a population metaheuristic for continuous optimisation. Its viruses have these elements:

- **Strong and common viruses.** The best viruses are *strong* and the rest *common*.
- **Replication.** Strong viruses replicate with small steps and common viruses with large
  steps.
- **Intensity.** It grows when the population stops improving and shrinks the strong viruses'
  steps.
- **Antivirus.** The immune response removes viruses from the population.
- **Population limit.** The population is cut back to its initial size when it grows too large.

## 2. Algorithm

Every new virus is improved by the problem's local search (LS); one LS call is one evaluation
of the budget.

```
input: problem P (random_solution, perturb, crossover, local_search, distance, key), budget B
pop ← { LS(random_solution()) : n_initial times }
intensity ← 1;  stall ← 0;  prev ← +∞;  floor(v) ← 1 for every virus v
p ← p_recomb;  s_co ← s_mut ← 1/2                       # co-infection probability and success rates
while evaluations < B:
    rank pop by key, the newest virus first among equal keys            # plateau drift
    S ← best n_strong viruses (strong);  C ← the rest (common)
    q ← immune score of every virus (quality rank + diversity rank)    # immune system
    k ← round(kick_strong / intensity)                                  # VOA's intensity rule
    for v in S:  repeat growth_strong times:
        with probability p:                                             # co-infection
            u ← binary tournament on q among the other viruses
            w ← LS(crossover(v, u));  s_co ← s_co + α([w better than v] − s_co)
        otherwise:                                                      # small change
            w ← LS(perturb(v, max(k, floor(v))))
            s_mut ← s_mut + α([w better than v] − s_mut)
            if w = v: floor(v) ← min(kick_common, floor(v) + 1)         # basin floor
        add w
    for v in C:  repeat growth_common times:  add LS(perturb(v, kick_common))
    p ← clip(s_co / (s_co + s_mut), p_min, 1 − p_min)                   # adaptive co-infection
    remove exact duplicates;  rank
    m ← mean key of the n_strong best
    if m < prev: stall ← 0  else: stall ← stall + 1;  intensity ← intensity + 1
    prev ← m
    if stall ≥ patience:                                                # stagnation restart
        keep only S; refill to n_initial with LS(perturb(best, kick_common))
        intensity ← 1;  stall ← 0;  prev ← +∞
    if |pop| > max_population:                                          # antivirus
        repeat until |pop| = n_initial: remove the common virus with the worst immune score
return best solution found
```

## 3. Mechanisms

**Replication and intensity (VOA).** Strong viruses replicate more (`growth_strong` offspring
each) and with small changes; common viruses replicate with large changes (`kick_common` moves
of the problem's kick neighbourhood). The intensity grows by one in every iteration in which the
mean quality of the strong viruses does not improve, and the strong change is
`round(kick_strong / intensity)` moves, as in VOA.

**Basin floor.** In a space of local optima the smallest changes are undone by the local
search: the offspring falls back into its parent's basin, the local search returns the parent
itself, and the evaluation is wasted. Each strong virus therefore keeps a minimum change, raised
by one move every time one of its offspring falls back (capped at `kick_common`). The intensity
rule still shrinks the change down to that floor.

**Plateau drift.** Among viruses of equal quality the newest ranks first, so an equally good new
virus takes its parent's place among the strong viruses, and the search moves across plateaus of
equal quality, as iterated local search does when it accepts equal moves.

**Co-infection.** When a strong virus replicates, it may co-infect a host cell with another
virus: the offspring combines the genetic material of both through the problem's recombination
operator (e.g. distance-preserving crossover for TSP, path-based crossover for TOP), then the
local search improves it. Co-infection exchanges information between viruses; without it the
population is a set of independent searches.

**Adaptive co-infection.** The probability `p` that a strong replication is a co-infection
follows the success of the two replication modes: each keeps an exponential moving average
(weight `adapt_rate`) of the share of offspring better than their parent, and `p` is the share of
co-infection in the sum (probability matching; Thierens 2005), bounded to [p_min, 1 − p_min].
The search thus leans on recombination where it pays off and on small changes where
single-trajectory search is stronger.

**Immune system (antivirus).** The immune system recognises viruses that are both poor and
similar to others. Each virus is scored by its quality rank plus `(1 − n_strong / m)` times its
diversity rank, where diversity is the mean distance (`Problem.distance`) to its `n_close`
nearest viruses (the biased fitness of Vidal et al. 2012). The score is used twice:

- **Antivirus:** when the population exceeds `max_population`, viruses are removed one at a time,
  the worst score first, until `n_initial` remain; strong viruses are never removed.
- **Partner choice:** co-infection partners are chosen by binary tournament on the score, so
  strong viruses combine with good *and* different viruses.

Distances: broken-pairs distance (share of adjacencies of one solution absent from the other) for
sequence representations (TSP, CVRP giant tours, TOP, PFSP); Hamming distance for assignment and
selection vectors (QAP, GAP, MKP).

**Stagnation restart.** After `patience` iterations without improvement of the strong viruses,
only the strong viruses survive, the population is refilled with large changes of the best virus,
and the intensity returns to 1.

## 4. Correspondence with the continuous VOA

| VOA (continuous) | DVOA (discrete) |
|---|---|
| strong / common viruses | the same, by rank of the key |
| replication of strong viruses in a small radius | small change (`perturb`) of `max(floor, round(kick_strong / intensity))` moves, or co-infection |
| replication of common viruses in a large radius | large change of `kick_common` moves |
| intensity grows when the strong viruses stop improving and shrinks their radius | the same; the shrinking stops at the basin floor |
| antivirus | immune system: removal by quality and similarity when the population is full |
| population limit | the same limit triggers the antivirus |
| — | co-infection with adaptive probability (recombination between viruses) |
| — | local search on every new virus (memetic design) |

## 5. Parameters

| Parameter | Default | Role |
|---|---|---|
| `n_initial` | 20 | initial population and size after an antivirus action |
| `n_strong` | 3 | number of strong viruses |
| `growth_strong`, `growth_common` | 4, 1 | offspring per strong / common virus |
| `kick_strong`, `kick_common` | tuned | strong change (before intensity) and common change, in kick moves |
| `max_population` | 40 | population size that triggers the antivirus |
| `patience` | tuned | iterations without improvement before a restart |
| `p_recomb` | 0.5 | initial co-infection probability |
| `adapt_rate`, `p_min` | 0.1, 0.1 | adaptation weight and bounds of the co-infection probability |
| `n_close` | 5 | neighbours in the diversity measure |

`kick_strong` (with `kick_common = 2 × kick_strong`) and `patience` are tuned per problem
(`docs/PROTOCOL.md`, Sec. 5). The other defaults were fixed by screening on the tuning instances
only.

## 6. Ablation switches

Each component can be switched off for the ablation study: `use_coinfection`, `use_adaptation`,
`use_immune` (off: survival of the best and uniform partners), `use_intensity`, `use_basin`,
`use_drift` and `use_restart`. The variants `dvoa-no*` (`dvoa.algorithms.ABLATIONS`) switch off
one each.

## References

- Burke, E. K., & Bykov, Y. (2017). The late acceptance hill-climbing heuristic. *European
  Journal of Operational Research*, 258(1), 70–78.
- Liang, Y.-C., & Cuevas Juárez, J. R. (2016). A novel metaheuristic for continuous optimization
  problems: Virus optimization algorithm. *Engineering Optimization*, 48(1), 73–93.
- Thierens, D. (2005). An adaptive pursuit strategy for allocating operator probabilities.
  *Proceedings of GECCO 2005*, 1539–1546.
- Vidal, T., Crainic, T. G., Gendreau, M., Lahrichi, N., & Rei, W. (2012). A hybrid genetic
  algorithm for multidepot and periodic vehicle routing problems. *Operations Research*, 60(3),
  611–624.
