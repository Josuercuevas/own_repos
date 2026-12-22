# Specification: from Chapter 6 of the dissertation to the code

This document maps every element of the discrete VOA (DVOA) in Chapter 6 of the dissertation
(*Virus Optimization Algorithm (VOA): A Novel Meta-heuristic for Optimization Problems*,
J. R. Cuevas, Yuan Ze University) to the code. It also lists every detail that the chapter leaves
open, with the choice made here. Chapter 6 is short: most of the decisions below are not in the
text, so results from this code are a **reconstruction**, not a re-run of the original program.

## 1. The algorithm

Chapter 6 keeps the original VOA and changes only how new viruses are created ("implementing VOA
to solve discrete optimization problem by just using different mechanism when generating
candidate solutions"). `dvoa.voa.DiscreteVOA` is therefore the VOA loop of Chapter 3:

| Element | Dissertation | Code |
|---|---|---|
| Initial population | random | `encoding.init(n_initial)` |
| Classification | best `S` viruses are strong, the rest common | rank by key, first `n_strong` are strong |
| Replication | `gr_s` children per strong, `gr_c` per common | `encoding.strong` / `encoding.common` |
| Intensity | +1 when the population average does not improve (Sec. 3.3.3.1) | same; used only by the real-coded encodings |
| Antivirus | Eq. (3-1): kill `rand(0, pop − S)` common viruses | `operators.antivirus`, same as the VOA_SelfAdaptive package |
| Population cap | reduce to the initial size above 1000 (Sec. 3.3.3) | same |
| Stopping | not stated in Chapter 6 | fixed budget of function evaluations (FEs) |

## 2. The five techniques (Sec. 6.2)

### 2.1 Smallest position value (`spv`, Table 6.1)
Genotype: real keys in [0, 1]^n. Replication: Eq. (3-2) for strong viruses, Eq. (3-3) for common
ones; out-of-range genes are redrawn. Decoding: the item with the smallest key first
(`argsort`, ties by index).

### 2.2 Transformation function (`tf`, Table 6.2)
The text: a sigmoid (Eq. 6-1) turns each gene into a binary digit, and the solution is "a matrix
of zeros and ones, representing the path". Code: the genotype is a position × item real matrix
in [−4, 4]^(n×n). Each gene becomes 1 with probability S(x) = 1/(1+e^−x), which is the usual
stochastic rule of binary PSO. **Not in the text**: a random 0/1 matrix is almost never a
permutation matrix, so a repair rule is needed. Here, position by position, the unused item with
a 1 and the largest S(x) is taken; if there is none, the unused item with the largest S(x). The
range [−4, 4] is the usual velocity clamp of binary PSO. Memory grows with n²: on a280 one
run peaks at about 6.5 GB.

### 2.3 Swap mutation (`swap`, Table 6.4)
Fig. 6.1, with Ts = 0.95 and Tc = 0.75 as stated. For each position a random number is drawn; if
it is larger than T, the position is swapped with another one chosen at random. The text says
this "ensured at least one swapping operation per strong virus and more than 2 swapping
operations per common member". That is not guaranteed: the expected number of swaps is
(1 − T)·n, e.g. 0.6 for a strong virus on a 12-item QAP. "Copy the same value contained in the
decision variable" (Fig. 6.1) would duplicate a value in a permutation; it is read as the swap.

### 2.4 "1-opt" (strong) and "2-opt" (common) (`opt`, Table 6.5)
Implemented **exactly as drawn in Fig. 6.3**:

* "1-opt" (Fig. 6.3a): cut the sequence once at k and exchange the two parts: x[k:] + x[:k].
* "2-opt" (Fig. 6.3b): cut twice at a < b and move the middle block to the front:
  x[a:b] + x[:a] + x[b:].

Two problems with the literal moves:

1. On a TSP the tour is closed, so the "1-opt" rotation gives **the same tour**: strong viruses
   never change their TSP value. (`tests/test_problems.py` checks this.)
2. Neither move is the usual operator with that name: 2-opt (Croes 1958) reverses a segment.

The text applies the move when a random number exceeds a threshold but gives no threshold for
this technique. The default T = 0 applies the move to every child.

Variant **`opt-corrected`** (not in the dissertation): insert move for strong viruses (the
operator Lu et al. 2017 use for strong viruses) and the true 2-opt reversal for common ones.

### 2.5 Newton method (`newton`, Table 6.3)
Genotype: the position of a body M in the plane, bounded by the items' bounding box.
Replication: Eq. (3-2)/(3-3). Decoding: each item i at point p_i is attracted with
F_i = G·m_M·m_i / r_i² (Eq. 6-2); items in decreasing force order form the permutation. Items
are the cities/customers (TSPLIB coordinates) for TSP, CVRP and TOP. QAP and GAP have no
coordinates: each item gets a fixed pseudo-random point in [0, 1]², seeded from the instance
name. **Not in the text**: the masses, G, and the points used for QAP/GAP.

Two consequences:

1. With constant G and masses, sorting by force is the same as sorting by distance to M. G and the
   masses cannot affect the result. The text's remark that "different values for the constants G,
   m1, and m2 may lead to a better performance" cannot hold unless the masses differ per item.
2. Ordering n points by distance from one point in the plane can produce only O(n⁴) of the n!
   permutations, so most solutions cannot be represented, and the optimum may not be among those that can.

Variant **`newton-mass`** (not in the dissertation): the genotype also holds one mass per item, so
the force order can be any permutation.

## 3. The problems (Sec. 6.3)

Chapter 6 names five problems but not the instances, the decoding of a permutation into a
solution, or the constraint handling. Every encoding produces a permutation of the problem's
items; the problems decode it as follows (`dvoa.problems`):

| Problem | Items | Decoding (choice made here) | Objective |
|---|---|---|---|
| TSP | cities | closed tour in permutation order | minimise length |
| CVRP | customers | giant tour, split greedily: open a new route when the next customer exceeds the capacity; fleet size not limited | minimise total length |
| QAP | facilities | facility i at location p[i] | minimise Σ a_ij · b_p(i)p(j) (QAPLIB) |
| GAP | jobs | each job, in order, to the feasible agent with the highest profit per unit of resource; if none fits, to the agent with most remaining capacity (infeasible) | **maximise** profit (OR-Library gap1-12 are maximisation problems) |
| TOP | customers | each customer, in order, to the first path that can still reach the end within Tmax; otherwise skipped | **maximise** collected score |

* **Distances (TSP, CVRP).** The published optima use TSPLIB's integer rounding. The dissertation
  reports non-integer values (e.g. 10740.50), so it seems to have used real-valued distances.
  `--distance real` (default) keeps real values; `--distance tsplib` rounds them.
* **GAP rule.** A highest-profit rule is also available (`make_problem(..., gap_rule="profit")`).
  It is not the default because it gives a feasible assignment for fewer than 0.5 % of random
  job orders on these instances (none on c848-1), against 97-100 % for the ratio rule.
* **Infeasible GAP solutions** rank below every feasible one during the search, and are never
  reported: results are the best *feasible* value found.
* **Objective direction.** GAP and TOP are maximisation problems. The dissertation's text and
  Fig. 6.6 treat lower TOP values as better; this code maximises, as the problems are defined.

## 4. Instances and the published tables

The tables call the instances "Instance 1" to "Instance 5". `dvoa.reference.CANDIDATES` records,
for each column, the library instance whose known optimum the published numbers point to (e.g.
every method reports exactly 1652.00 on QAP Instance 1, the optimum of had12), with a confidence
level. These are inferences. TOP instances could not be identified, so TOP is implemented and
tested but not compared.

`dvoa-experiment audit` checks the published tables without running anything:

* **impossible**: an average outside [min, max] (4 cells).
* **impossible-if-standard**: a non-integer best or worst run on QAP, GAP or TOP, whose standard
  instances have integer costs, profits or scores.
* **impossible-if-candidate**: a GAP value above the known maximum of the candidate instance.
* **check**: a TSP/CVRP minimum below the rounded-distance optimum, which real-valued distances
  could explain.

## 5. Settings not given in Chapter 6

| Setting | Value used | Reason |
|---|---|---|
| Initial population, S, gr_s, gr_c, cap | 50, 10, 8, 2, 1000 | defaults of the original VOA in the dissertation (Sec. 5.3, medium DoE levels of Table 5.1) |
| Budget | 100,000 FEs (main), 1,000,000 FEs (check) | not stated; both reported |
| Runs | 50 | Sec. 6.3 |
| Swap thresholds | Ts = 0.95, Tc = 0.75 | Sec. 6.2.3 |
| 1-opt/2-opt threshold | 0 | not stated |
| SPV key range | [0, 1] | not stated; any range gives the same orders |
| TF gene range | [−4, 4] | not stated; binary-PSO convention |
| Newton G, masses | 1 | not stated; they cannot change the order (Sec. 2.5) |

## 6. Reproducibility

* Each run's seed is `SeedSequence(base_seed, spawn_key=(crc32(method), crc32(instance), run))`,
  default base seed 20261222. A run depends only on its own task, so results do not depend on
  the number of workers or on the order of execution.
* `runs.jsonl` keeps, for every run, the task, the best value, the best permutation (so the value
  can be checked independently), the convergence trace and the run time. `metadata.json` records
  the package, Python and NumPy versions, the platform and the command.
* The evaluator stops with an error if a feasible solution ever beats a proven optimum, which
  would indicate a bug in a decoder or a reference value.
