"""Development-stage diagnostic. Usage (from the repository root):
    python scripts/development/diag_kicks.py results/development/tuning/tuned.json
It re-implements the first version of DVOA (results/development) with counters.

Diagnostic (tuning instances only): for DVOA v1 strong offspring, by kick size: share of
offspring whose local optimum is already in the population (wasted), share that improve the
parent, and how often each kick size is used. ILS for comparison: share of kicks returning to the
current solution."""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from dvoa.algorithms.voa import DVOAConfig, antivirus
from dvoa.algorithms.base import Budget, BudgetExhausted, Population
from dvoa.bench import suites
from dvoa.problems import load

TUNED = json.load(open(sys.argv[1]))


def run(args):
    kind, inst, seed = args
    p = load(kind, inst)
    c = DVOAConfig(**TUNED["dvoa"][kind]["params"])
    rng = np.random.default_rng(seed)
    b = Budget(p, suites.budget(kind, inst))
    use, dup, imp = Counter(), Counter(), Counter()
    cdup = [0, 0]
    pop = Population(); intensity, stall, prev = 1, 0, np.inf
    try:
        for _ in range(c.n_initial):
            pop.add(*b.submit(p.random_solution(rng)))
        pop.sort()
        while True:
            s = min(c.n_strong, len(pop))
            ks = max(1, int(round(c.kick_strong / intensity)))
            new = []
            for i in range(len(pop)):
                k, n = (ks, c.growth_strong) if i < s else (c.kick_common, c.growth_common)
                for _ in range(n):
                    sol, key = b.submit(p.perturb(pop.sols[i], k, rng))
                    isdup = sol.tobytes() in pop._seen or any(sol.tobytes() == x.tobytes() for x, _ in new)
                    if i < s:
                        use[k] += 1; dup[k] += isdup; imp[k] += key < pop.keys[i]
                    else:
                        cdup[0] += isdup; cdup[1] += 1
                    new.append((sol, key))
            for so, k in new:
                pop.add(so, k)
            pop.sort()
            sm = float(np.mean(pop.keys[:s]))
            if sm < prev: stall = 0
            else: stall += 1; intensity += 1
            prev = sm
            keep, _ = antivirus(np.asarray(pop.keys), s, rng); pop.keep(keep)
            if stall >= c.patience:
                pop.truncate(s)
                while len(pop) < c.n_initial:
                    pop.add(*b.submit(p.perturb(pop.sols[0], c.kick_common, rng)))
                pop.sort(); intensity, stall, prev = 1, 0, np.inf
            if len(pop) > c.max_population:
                pop.truncate(c.n_initial)
    except BudgetExhausted:
        pass
    # ILS: share of kicks whose local optimum equals the current solution
    ic = TUNED["ils"][kind]["params"]
    rng = np.random.default_rng(seed + 1000)
    b = Budget(p, suites.budget(kind, inst))
    same = tot = 0
    try:
        cur, ck = b.submit(p.random_solution(rng))
        st = 0
        while True:
            cand, k = b.submit(p.perturb(cur, ic["kick"], rng))
            same += cand.tobytes() == cur.tobytes(); tot += 1
            st = 0 if k < ck else st + 1
            if k <= ck: cur, ck = cand, k
            if ic["restart_after"] and st >= ic["restart_after"]:
                cur, ck = b.submit(p.random_solution(rng)); st = 0
    except BudgetExhausted:
        pass
    return kind, dict(use), dict(dup), dict(imp), cdup, same / max(1, tot), ic["kick"]


if __name__ == "__main__":
    tasks = [(k, i, s) for k in suites.KINDS for i in suites.TUNING[k] for s in range(3)]
    agg = defaultdict(lambda: [Counter(), Counter(), Counter(), [0, 0], [], None])
    with ProcessPoolExecutor(14) as ex:
        for kind, u, d, im, cd, ils_same, ik in ex.map(run, tasks):
            a = agg[kind]; a[0].update(u); a[1].update(d); a[2].update(im)
            a[3][0] += cd[0]; a[3][1] += cd[1]; a[4].append(ils_same); a[5] = ik
    for kind in suites.KINDS:
        u, d, im, cd, ils, ik = agg[kind]
        tot = sum(u.values())
        print(f"{kind}: strong kicks (tuned k_s={TUNED['dvoa'][kind]['params']['kick_strong']}); "
              f"common duplicate share {cd[0]/max(1,cd[1]):.2f}; ILS (kick {ik}) returns to current {np.mean(ils):.2f}")
        for k in sorted(u):
            print(f"   k={k:2d} used {100*u[k]/tot:5.1f}%  duplicate {d[k]/u[k]:.2f}  improves parent {im[k]/u[k]:.3f}")
