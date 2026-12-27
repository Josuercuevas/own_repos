"""Design screening of co-infection and immune recognition (TUNING instances only).

DVOA variants against the tuned ILS and MA, 10 runs each, base seed 20261225 (distinct from the
test 20261222, tuning 20261223 and earlier screening 20261224 streams). The kick sizes of every
DVOA variant are the tuned ones; the variants differ only in ``p_recomb`` and ``antivirus_mode``.

    python scripts/development/screen_v2.py results/tuning/tuned.json out.jsonl
"""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import rankdata
from dvoa.bench import suites
from dvoa.bench.runner import Task, execute, params_json

TUNED = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
RUNS = 10
SEED = 20261225
VARIANTS = {
    "mut": {"p_recomb": 0.0, "antivirus_mode": None},          # tuned mutation-only DVOA
    "mut-imm": {"p_recomb": 0.0, "antivirus_mode": "immune"},
    "rec25": {"p_recomb": 0.25, "antivirus_mode": None},
    "rec50": {"p_recomb": 0.5, "antivirus_mode": None},
    "rec25-imm": {"p_recomb": 0.25, "antivirus_mode": "immune"},
    "rec50-imm": {"p_recomb": 0.5, "antivirus_mode": "immune"},
}


def tasks():
    out = []
    for kind in suites.KINDS:
        for inst in suites.TUNING[kind]:
            ev = suites.budget(kind, inst)
            for label, extra in VARIANTS.items():
                p = dict(TUNED["dvoa"][kind]["params"])
                p["p_recomb"] = extra["p_recomb"]
                if extra["antivirus_mode"]:
                    p["antivirus_mode"] = extra["antivirus_mode"]
                out += [(label, Task("dvoa", kind, inst, r, ev, params_json(p), SEED)) for r in range(RUNS)]
            for alg in ("ils", "ma"):
                p = TUNED[alg][kind]["params"]
                out += [(alg, Task(alg, kind, inst, r, ev, params_json(p), SEED)) for r in range(RUNS)]
    return out


def job(x):
    label, t = x
    row = execute(t)
    return label, t.kind, t.instance, row["gap_percent"], row["seconds"]


if __name__ == "__main__":
    res = defaultdict(list)
    with ProcessPoolExecutor(14) as ex, open(OUT, "w") as fh:
        for label, kind, inst, gap, sec in ex.map(job, tasks(), chunksize=2):
            res[(kind, inst, label)].append(gap)
            fh.write(json.dumps([label, kind, inst, gap, sec]) + "\n")
    labels = list(VARIANTS) + ["ils", "ma"]
    allranks = []
    for kind in suites.KINDS:
        print(f"== {kind}")
        ranks = []
        for inst in suites.TUNING[kind]:
            means = [np.mean(res[(kind, inst, l)]) for l in labels]
            ranks.append(rankdata(means))
            print(f"  {inst:12s} " + " ".join(f"{l}={m:.3f}" for l, m in zip(labels, means)))
        allranks += ranks
        print("  avg rank: " + " ".join(f"{l}={r:.2f}" for l, r in zip(labels, np.mean(ranks, 0))))
    print("== all 18 tuning instances, avg rank: "
          + " ".join(f"{l}={r:.2f}" for l, r in zip(labels, np.mean(allranks, 0))))
