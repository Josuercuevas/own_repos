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
