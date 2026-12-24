"""Design screening of the development stage (docs/PROTOCOL.md, Sec. 2; docs/ALGORITHM.md, Sec. 4).

DVOA variants against the tuned ILS and MA on the TUNING instances only, 10 runs each, base seed
20261224. Usage (from the repository root):

    python scripts/development/screen.py results/development/tuning/tuned.json out.jsonl ROUND

ROUND 2 and 3 reproduce results/development/screening/screen{2,3}.txt. Round 1 also tested an
adaptive split of the offspring between strong and common viruses ("adapt-*"); that option was
rejected and removed from the code, so only the round-1 variants without it can still be run.
Every variant starts from the first version of DVOA (no basin floor, ties keep the older virus),
which was the default when the screening was run.
"""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import rankdata
from dvoa.bench import suites
from dvoa.bench.runner import Task, execute, params_json

TUNED = json.load(open(sys.argv[1]))
ROUND = sys.argv[3] if len(sys.argv) > 3 else "1"
OUT = sys.argv[2]
RUNS = 10
SEED = 20261224  # screening stream, distinct from tuning (20261223) and test (20261222)
VARIANTS2 = {
    "noint": {"use_intensity": False},
    "basin": {"kick_floor": "basin"},
    "basin-ks2x": {"kick_floor": "basin", "_ks_mult": 2},
    "noint-ksILS": {"use_intensity": False, "_ks_ils": True},
}
VARIANTS3 = {
    "newer": {"ties": "newer"},
    "newer-basin-ks2x": {"ties": "newer", "kick_floor": "basin", "_ks_mult": 2},
    "newer-noint-ksILS": {"ties": "newer", "use_intensity": False, "_ks_ils": True},
    "newer-basin-ks2x-noav": {"ties": "newer", "kick_floor": "basin", "_ks_mult": 2, "use_antivirus": False},
}
VARIANTS = {
    "v1-fixed-voa": {},
    "fixed-worse": {"antivirus_mode": "worse"},
    # "adapt-voa", "adapt-worse", "adapt-noav": adaptive replication, removed from the code
}


ACTIVE = None
WITH_BASELINES = True


def tasks():
    out = []
    for kind in suites.KINDS:
        for inst in suites.TUNING[kind]:
            ev = suites.budget(kind, inst)
            for label, extra in ACTIVE.items():
                p = {**TUNED["dvoa"][kind]["params"], "kick_floor": "none", "ties": "older",
                     **{k: v for k, v in extra.items() if not k.startswith("_")}}
                if extra.get("_ks_mult"):
                    p["kick_strong"] *= extra["_ks_mult"]
                if extra.get("_ks_ils"):
                    p["kick_strong"] = TUNED["ils"][kind]["params"]["kick"]
                out += [(label, Task("dvoa", kind, inst, r, ev, params_json(p), SEED)) for r in range(RUNS)]
            for alg in (("ils", "ma") if WITH_BASELINES else ()):
                p = TUNED[alg][kind]["params"]
                out += [(alg, Task(alg, kind, inst, r, ev, params_json(p), SEED)) for r in range(RUNS)]
    return out


def job(x):
    label, t = x
    row = execute(t)
    return label, t.kind, t.instance, row["gap_percent"], row["info"].get("dynamics")


if __name__ == "__main__":
    ACTIVE = {"1": VARIANTS, "2": VARIANTS2, "3": VARIANTS3}[ROUND]
    WITH_BASELINES = ROUND == "1"
    res = defaultdict(list)
    with ProcessPoolExecutor(14) as ex, open(OUT, "w") as fh:
        for label, kind, inst, gap, dyn in ex.map(job, tasks(), chunksize=2):
            res[(kind, inst, label)].append(gap)
            fh.write(json.dumps([label, kind, inst, gap, dyn]) + "\n")
    labels = list(ACTIVE) + (["ils", "ma"] if WITH_BASELINES else [])
    for kind in suites.KINDS:
        print(f"== {kind}")
        ranks = []
        for inst in suites.TUNING[kind]:
            means = [np.mean(res[(kind, inst, l)]) for l in labels]
            ranks.append(rankdata(means))
            print(f"  {inst:12s} " + " ".join(f"{l}={m:.3f}" for l, m in zip(labels, means)))
        print("  avg rank: " + " ".join(f"{l}={r:.2f}" for l, r in zip(labels, np.mean(ranks, 0))))
