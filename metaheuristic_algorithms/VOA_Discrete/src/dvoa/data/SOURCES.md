# Benchmark instance files

All files are unmodified copies of public benchmark libraries, downloaded on 2026-12-21. They
are included so that the experiments run without network access and on exactly the same data.

| Folder | Library | Downloaded from | Files |
|---|---|---|---|
| `tsp/` | TSPLIB (G. Reinelt, 1991) | `https://raw.githubusercontent.com/mastqe/tsplib/master/` (mirror; the Heidelberg site did not respond) | bier127, att48, berlin52, eil76, a280 |
| `qap/` | QAPLIB (Burkard, Karisch, Rendl, 1997) | `https://coral.ise.lehigh.edu/wp-content/uploads/2014/07/data.d/` and `.../soln.d/` | had12, had16, had20, kra30a, kra30b, kra32 (`.dat` + `.sln`) |
| `cvrp/` | Augerat et al. set A (1995) | `https://neo.lcc.uma.es/vrp/wp-content/data/instances/Augerat/A-VRP.zip` | A-n32-k5, A-n46-k7, A-n48-k7, A-n53-k7, A-n61-k9, A-n65-k9, A-n69-k9 |
| `gap/` | OR-Library GAP (J. E. Beasley) | `http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/` | gap1, gap3, gap4, gap5, gap8, gap12 |
| `top/` | Tsiligirides / Chao TOP set 1 | `https://www.mech.kuleuven.be/en/mim/op/instances/TsiligiridesTOP1` | p1.2.*, p1.3.*, p1.4.* |

Notes on reference values (used by `dvoa.instances`):

* **TSP**: TSPLIB optimal tour lengths (bier127 118282, att48 10628, berlin52 7542, eil76 538,
  a280 2579). They hold for TSPLIB's integer-rounded distances (`--distance tsplib`).
* **QAP**: recomputed from the permutation in each `.sln` file. `kra30a.sln` and `kra30b.sln` list
  the inverse permutation of the convention used by the `had*.sln` files, and `kra32.sln` prints
  88900 although its own permutation costs 88700 (the value given on the QAPLIB site).
* **CVRP**: taken from the `COMMENT` line of each file. "Optimal value" entries are proven optima.
  "Best value" entries (A-n48-k7, A-n61-k9, A-n65-k9, A-n69-k9) are the best known when the file
  was written and are not used for sanity checks.
* **GAP**: optimal values from OR-Library's `gapinfo.html`, which states they are for the problems
  "solved as maximisation problems".
* **TOP**: no reference values are recorded.

## Collected 2026-12-22

All instance files below are unmodified copies (byte-identical to the downloaded/extracted
files). Files that were already present were compared with the new downloads and are
byte-identical (tsp: att48, berlin52, bier127, eil76, a280; cvrp: the seven A-n* files; qap: the
six had/kra files and their `.sln`; gap: gap1/3/4/5/8/12; top: all p1.* files). Reference values
are collected in `bks.csv` (`kind,key,value,sense,status,source`, 524 rows).

### What was downloaded

| Folder | Files now | Library | Downloaded from |
|---|---|---|---|
| `tsp/` | 51 `.tsp` | TSPLIB symmetric (Reinelt 1991) | `https://raw.githubusercontent.com/mastqe/tsplib/master/<name>.tsp`; optima from `.../master/solutions` |
| `cvrp/` | 74 `.vrp` (A: 27, B: 23, P: 24) | Augerat et al. 1995 sets A, B, P | `https://neo.lcc.uma.es/vrp/wp-content/data/instances/Augerat/{A,B,P}-VRP.zip`; values from CVRPLIB `https://galgos.inf.puc-rio.br/cvrplib/index.php/en/instances` |
| `qap/` | 132 `.dat` + 124 `.sln` | QAPLIB (Burkard, Karisch, Rendl 1997), every instance with n <= 100 | `https://coral.ise.lehigh.edu/wp-content/uploads/2014/07/qapdata.tar.gz` and `qapsoln.tar.gz` |
| `gap/` | 16 OR-Library files (`gap1.txt`..`gap12.txt`, `gapa.txt`..`gapd.txt`) + 45 Yagiura files (`c05100`..`c801600`, `d05100`..`d801600`, `e05100`..`e801600`) | OR-Library GAP (Beasley); Yagiura types C/D/E | `https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/` (http redirects to https); `http://www.al.cm.is.nagoya-u.ac.jp/~yagiura/gap/gap_{c,d,e}.tar.gz` |
| `top/` | 387 `.txt` (sets 1-7: 54, 33, 60, 60, 78, 42, 60) | Chao, Golden, Wasil 1996 (sets 1-3 derived from Tsiligirides) | `https://www.mech.kuleuven.be/en/mim/op/instances/{TsiligiridesTOP1,TsiligiridesTOP2,TsiligiridesTOP3,ChaoTOP4,ChaoTOP5,ChaoTOP6,ChaoTOP7}` (zip files) |

Excluded QAPLIB instances (n > 100) at first: esc128, tai150b, tai256c, tho150 (the first three were added later; see "Held-out instances").

### Reference values: sources and status (`bks.csv`)

| kind | rows | status | source |
|---|---|---|---|
| tsp | 51 | optimal | mastqe mirror `solutions` file |
| cvrp | 74 | optimal (all 74 marked "optimal: yes" on CVRPLIB) | CVRPLIB instance table |
| qap | 124 | unknown | header line of each `.sln` (kra32 corrected, see below) |
| gap (gap1-12) | 60 | optimal, **max** | OR-Library `gapinfo.html` |
| gap (types A-E) | 57 | 49 optimal, 8 best_known, min | `fontanf/generalizedassignmentsolver` `data/data.csv`, commit cd237cae (2020-12-15) |
| top | 157 | 27 optimal, 130 best_known, max | `Solutions-Published.xlsx` ("Best" column) in `http://www.leandro-coelho.com/wp-content/uploads/2020/06/TOP-Instances-and-Solutions_Final.zip` (Hammami, Rekik, Coelho, C&OR 2020) |

### Instance naming inside multi-problem files

* `gapN.txt` each holds 5 problems, in this order: gap1 = c515-1..c515-5, gap2 = c520-*, gap3 = c525-*,
  gap4 = c530-*, gap5 = c824-*, gap6 = c832-*, gap7 = c840-*, gap8 = c848-*, gap9 = c1030-*,
  gap10 = c1040-*, gap11 = c1050-*, gap12 = c1060-* (names from `gapinfo.html`; the k-th problem in the
  file is `-k`). Sizes checked by parsing: 5x15, 5x20, 5x25, 5x30, 8x24, 8x32, 8x40, 8x48, 10x30, 10x40,
  10x50, 10x60 (agents x jobs).
* `gapa.txt`..`gapd.txt` each hold 6 problems in this order: `?05100, ?05200, ?10100, ?10200, ?20100,
  ?20200` (m = 5, 5, 10, 10, 20, 20; n = 100, 200, 100, 200, 100, 200), with `?` = a, b, c, d.
  These are token-for-token identical to Yagiura's individual files of the same name (checked for all 24),
  as Yagiura's page states. Keys a05100..d20200 in `bks.csv` refer to these problems; c/d/e files of
  Yagiura are also stored individually (without extension).
* TOP keys are file stems (`p4.2.a`); `pS.M.x` = set S, M vehicles.

### Caveats

* **TSP.** All 51 files have `EDGE_WEIGHT_TYPE` EUC_2D (49) or ATT (att48, att532); none are GEO,
  EXPLICIT or CEIL_2D. All 51 optima from the mirror's `solutions` file agree with the Heidelberg
  TSPLIB95 `STSP.html` page, read from the Wayback Machine copy
  `https://web.archive.org/web/20231203135812/http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/STSP.html`
  (the live Heidelberg site timed out). Optima hold for TSPLIB integer distances (nint for EUC_2D,
  pseudo-Euclidean for ATT).
* **CVRP rounding.** CVRPLIB values use distances rounded to the nearest integer (TSPLIB EUC_2D
  convention). This was verified: the 74 CVRPLIB `.sol` files
  (`.../cvrplib/index.php/en/download/bks/<id>`) were downloaded, and recomputing every route with nint
  distances reproduces the stated cost, visits every customer once and respects capacity, for all 74.
  The CVRPLIB instance data (coordinates, demands, capacity) are identical to the Augerat zip files
  (ignoring `NAME`/`COMMENT`).
* **CVRP file name A-n44-k7.vrp.** The Augerat A zip ships this file under the name `A-n44-k7.vrp`, but its
  `NAME` line and CVRPLIB call it **A-n44-k6** (6 trucks; optimum 937). The file was kept with its
  original name, so the `bks.csv` key is `A-n44-k7`. Use 6 vehicles if the vehicle count is read from the name.
* **CVRP COMMENT values are outdated** and differ from CVRPLIB for 29 instances (COMMENT -> CVRPLIB):
  A-n60-k9 1408->1354, A-n61-k9 1035->1034, A-n62-k8 1290->1288, A-n63-k10 1315->1314,
  A-n63-k9 1634->1616, A-n64-k9 1402->1401, A-n65-k9 1177->1174, A-n69-k9 1168->1159,
  A-n80-k10 1764->1763, B-n50-k8 1313->1312, B-n63-k10 1537->1496, B-n66-k9 1374->1316,
  B-n67-k10 1033->1032, B-n68-k9 1304->1272, B-n78-k10 1266->1221, P-n16-k8 435->450,
  P-n20-k2 220->216, P-n23-k8 554->529, P-n50-k8 649->631, P-n51-k10 745->741, P-n55-k10 669->694,
  P-n55-k15 856->989, P-n55-k7 524->568, P-n55-k8 576->588, P-n60-k10 706->744, P-n60-k15 905->968,
  P-n70-k10 834->827, P-n76-k4 589->593, P-n76-k5 631->627. Several P "Best value" comments are
  *below* the proven optimum, so they are not valid for the rounded-integer convention. Use `bks.csv`,
  not the COMMENT line. This replaces the CVRP note in the 2026-12-21 section above.
* **QAP status is "unknown" for every instance.** The QAPLIB instance/solution page
  (`https://coral.ise.lehigh.edu/data-sets/qaplib/qaplib-problem-instances-and-solutions/`) returned
  HTTP 403 to the download client. Whether each value is a proven optimum or only a best known value
  was not recorded. It has to be filled in from that page by hand.
* **QAP without `.sln`** (no reference value in `bks.csv`): esc32a, esc32b, esc32c, esc32d, esc32h,
  esc64a, tai10a, tai10b.
* **QAP `.sln` checks.** Every `.sln` permutation was re-evaluated against its `.dat`. In 122 of 124 files the
  header value equals the cost of the listed permutation (for some files only under the inverse
  permutation, as already noted for kra30a/b). Exceptions: `kra32.sln` header says 88900, but its
  permutation costs 88700 (88700 used, as in the 2026-12-21 note). `tai40a.sln` lists a **0-based**
  permutation (all other files are 1-based); with 0-based indexing it costs 3139370 = header.
* **GAP sense.** gap1-12 values are for the **maximisation** version (OR-Library). The same files solved
  as minimisation have different optima: for example, fontanf's data.csv gives 261 for c515-1 (min), against 336 (max).
  Types A-E are **minimisation** (Yagiura: "Types D and E ... should be solved as minimization problems;
  otherwise they are trivial").
* **GAP A-E values come from one secondary source** (F. Fontan's solver repository, 2020). Neither
  OR-Library nor Yagiura's page lists values. The `best_known` rows there (no proven optimum in that file) are
  c801600 16285 (bound 16284), d20200 12244 (12235), d20400 24567 (24563), d40400 24356 (24350),
  d30900 54838 (54834), d60900 54554 (54551), d201600 97825 (97824), d401600 97105 (bound also
  97105, but the file leaves "Optimum" empty; kept as best_known). Dang, Durrell & Letchford (Oper. Res.
  Lett., "An Application of Semi-Lagrangian Relaxation to the GAP", preprint
  `https://www.lancaster.ac.uk/staff/letchfoa/articles/gap-slr.pdf`) report proving optimality of
  c401600, d20100 and d20400. Its table values could not be extracted, so d20400 stays best_known at
  24567 and should be re-checked against that paper.
* **TOP coverage.** No source with per-instance values for all 387 instances was found. `bks.csv` holds the
  157 "relevant" instances of sets 4-7 (set 4: 54, set 5: 45, set 6: 15, set 7: 43) from the Hammami et al.
  spreadsheet. **The other 230 instances have no reference value.** These are all of sets 1-3 and the
  set 4-7 instances on which all heuristics agree, so they were left out of those comparisons.
  Status `optimal` (27 rows) uses
  Bianchessi, Mansini & Speranza (ITOR 2018, Table 4, post-print
  `https://air.unimi.it/bitstream/2434/609523/4/bc_top_reviewed.pdf`; 24 instances) and Hammami et al.
  (CIRRELT-2019-51 `https://www.cirrelt.ca/documentstravail/cirrelt-2019-51.pdf`, Table 10: p4.3.o/p/q).
  All 27 optima equal the spreadsheet values. Many other rows are also proven optimal in the literature
  (Bianchessi et al. report 327/387 solved), but no per-instance list was collected, so they are marked
  `best_known`.
* **TOP disagreements.** p4.4.n: the CIRRELT paper's BKS column says 977 (Tang & Miller-Hooks 2005),
  but the spreadsheet "Best" column and all later methods give 976. 976 is used. p4.2.q: Vidal et al. 2014
  (arXiv 1401.3794, Table "results-TOP1") lists BKS 1267; Hammami et al. give 1268 (found by Kim et al.
  2013 / Dang et al. 2013). 1268 is used. The other 137 instances that appear in both Vidal et al.'s
  LaTeX tables and the spreadsheet agree.
* **TOP instance files** in the Hammami/Coelho zip (387 files) are byte-identical to the KU Leuven files.
  Chao et al.'s own 1996 results used a different rounding and are not comparable (as noted by
  Hammami et al.).

## CVRP set X (added 2026-12-22)

- **Files.** `cvrp/X-*.vrp` (100 instances) and `cvrp/X-*.sol` (their best known solutions),
  unmodified. They come from the CVRPLIB downloads
  `https://galgos.inf.puc-rio.br/cvrplib/index.php/en/download/instance-set/17` (`X.7z`) and
  `.../download/instance-set-bks/17` (`X-solutions.7z`). Reference: Uchoa, Pecin, Pessoa, Poggi,
  Vidal & Subramanian, "New benchmark instances for the Capacitated Vehicle Routing Problem",
  EJOR 257 (2017).
- **Conventions,** as stated by CVRPLIB for set X: Euclidean distances rounded to the nearest
  integer (TSPLIB), cost = total distance, number of routes free. These are exactly the CVRP
  model's conventions.
- **Reference values.** The `bks.csv` rows `cvrp,X-*` hold the values and the optimal / not
  optimal flag of the CVRPLIB instance table, accessed 2026-12-22: 61 optimal, 39 best known.
- **Check.** Every `.sol` file was recomputed with the model's distances. Each visits every
  customer once, respects capacity, and its cost equals both the printed `Cost` and the table
  value. This is a unit test: `tests/test_models.py::test_cvrp_x_reference_solutions_reach_their_values`.
- **Augerat sets A, B, P.** Their CVRPLIB optima assume a fixed number of vehicles. With a free
  number of routes, cheaper solutions exist, for example on P-n55-k15. Their `bks.csv` status is
  therefore `fixed_fleet`, and they are used only in unit tests, never in the benchmark.

## Held-out instances (added 2026-12-23)

Added for the held-out suite (`docs/PROTOCOL.md`, Sec. 4).

| Folder | Files | Source | Reference values (`bks.csv`) |
|---|---|---|---|
| `tsp/` | u1060, vm1084, pcb1173, d1291, rl1304, rl1323, nrw1379, fl1400, u1432 (`.tsp`) | `https://raw.githubusercontent.com/mastqe/tsplib/master/<name>.tsp` | proven optima from `.../master/solutions` (status `optimal`) |
| `qap/` | esc128, tai150b, tho150 (`.dat` + `.sln`) | `qapdata.tar.gz` and `qapsoln.tar.gz` above | header line of each `.sln` (status `unknown`, as for every QAP row). The permutations of esc128 and tho150 reach their value in the inverse convention; the test suite checks every `.sln` |

The held-out CVRP instances (set X, 410 ≤ n ≤ 490) were already vendored with set X.
QAPLIB instance tai256c (n = 256) is still excluded.

## Permutation flow shop: Taillard instances (added 2026-12-27)

- **Instances.** The 120 instances of E. Taillard, "Benchmarks for basic scheduling problems",
  EJOR 64 (1993) 278-285, are generated by Taillard's published random generator from their
  published time seeds (`dvoa.instances.taillard_pfsp`). The seeds and the generator are those of
  OR-Library `flowshop2.txt` (`https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/flowshop2.txt`,
  accessed 2026-12-27); they are stored in `pfsp/taillard.csv` (key, jobs, machines, time seed).
  The first row of ta001 is reproduced exactly (unit test).
- **Reference values.** `pfsp/Taillard_UB_Schedules_v9.csv`: O. Brunner, "Permutation Flow-shop:
  Taillard and VFR benchmarks best known solutions", Zenodo, version 9 (2026-02-07),
  doi:10.5281/zenodo.18514248, licence CC BY 4.0, vendored unchanged. It gives, for each
  instance, the lower and upper bounds, an optimality flag and a best known schedule. The
  `bks.csv` rows `pfsp,*` hold the upper bounds (108 `optimal`, 12 `best_known`).
- **Check.** Every one of the 120 schedules reproduces its upper bound exactly with the PFSP model
  on the generated instances (unit test `test_taillard_instances_and_best_known_schedules`).

## Multidimensional knapsack: Chu & Beasley instances (added 2026-12-27)

- **Instances.** `mkp/mknapcb1.txt` ... `mknapcb9.txt` (270 instances; 5, 10 and 30 constraints
  with 100, 250 and 500 items), from OR-Library
  (`https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/`, accessed 2026-12-27); P.C. Chu and
  J.E. Beasley, "A genetic algorithm for the multidimensional knapsack problem", Journal of
  Heuristics 4 (1998) 63-86. Keys `mk{m}.{n}-{kk}` follow the problem names of `mkcbres.txt`.
- **Reference values.** `mkp/mkcbres.txt` (OR-Library, vendored unchanged) lists the best
  feasible values of Chu & Beasley's algorithm and the optima of the LP relaxations. The
  `bks.csv` rows `mkp,*` hold the LP optima, status `lp_bound`: they are upper bounds, and the
  reported gap is the distance to the bound, as in Chu & Beasley. Two of them were recomputed
  with SciPy's HiGHS solver (unit test), and five more by hand, all to within 1e-9.
