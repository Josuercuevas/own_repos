"""Development-stage diagnostic. Usage (from the repository root):
    python scripts/development/diag_sources.py results/development/tuning/tuned.json
It re-implements the first version of DVOA (results/development) with counters.

Diagnostic (development only, tuning instances only): where does DVOA spend its evaluations and
which evaluations improve the best solution? Instrumented copy of DVOA.run; same logic."""
import json, sys
from collections import Counter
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
    evals, impr, gain = Counter(), Counter(), Counter()
    popsize = []
    def sub(sol, src):
        before = b.best_key
        out = b.submit(sol)
        evals[src] += 1
        if b.best_key < before:
            impr[src] += 1
            if np.isfinite(before):
                gain[src] += before - b.best_key
        return out
    pop = Population(); intensity, stall, prev = 1, 0, np.inf
    try:
        for _ in range(c.n_initial):
            pop.add(*sub(p.random_solution(rng), "init"))
        pop.sort()
        while True:
            popsize.append(len(pop))
            s = min(c.n_strong, len(pop))
            ks = max(1, int(round(c.kick_strong / intensity)))
            new = []
            for i in range(s):
                for _ in range(c.growth_strong):
                    new.append(sub(p.perturb(pop.sols[i], ks, rng), "strong"))
            for i in range(s, len(pop)):
                for _ in range(c.growth_common):
                    new.append(sub(p.perturb(pop.sols[i], c.kick_common, rng), "common"))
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
                    pop.add(*sub(p.perturb(pop.sols[0], c.kick_common, rng), "restart"))
                pop.sort(); intensity, stall, prev = 1, 0, np.inf
            if len(pop) > c.max_population:
                pop.truncate(c.n_initial)
    except BudgetExhausted:
        pass
    return kind, inst, dict(evals), dict(impr), dict(gain), float(np.mean(popsize))


if __name__ == "__main__":
    tasks = [(k, i, s) for k in suites.KINDS for i in suites.TUNING[k] for s in range(5)]
    agg = {}
    with ProcessPoolExecutor(14) as ex:
        for kind, inst, ev, im, ga, ps in ex.map(run, tasks):
            a = agg.setdefault(kind, [Counter(), Counter(), Counter(), []])
            a[0].update(ev); a[1].update(im); a[2].update(ga); a[3].append(ps)
    for kind, (ev, im, ga, ps) in agg.items():
        tot = sum(ev.values()); gt = sum(ga.values()) or 1
        print(f"{kind}: mean population {np.mean(ps):.1f}")
        for src in ["init", "strong", "common", "restart"]:
            print(f"   {src:8s} evals {100*ev[src]/tot:5.1f}%  best-improvements {im[src]:5d}"
                  f"  ({1000*im[src]/max(1,ev[src]):.1f}/1000 evals)  share of improvement after init {100*ga[src]/gt:5.1f}%")
