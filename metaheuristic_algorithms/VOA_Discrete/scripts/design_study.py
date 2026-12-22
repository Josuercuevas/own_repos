#!/usr/bin/env python
"""Design study of docs/ALGORITHM.md Sec. 4 (tuning instances only). Kept verbatim as run on
2026-12-22 for transparency; variant "strong+restart" became DVOA (patience = 2 * kick_strong = 8).
"orig" is the literal first version (population-mean intensity, no restart), re-expressed
through DVOAx because dvoa.algorithms.voa now holds the adopted design.
Run: python scripts/design_study.py   (about 25 minutes, single process)."""
import numpy as np, sys
from dataclasses import replace
from dvoa.problems import load
from dvoa.algorithms import make
from dvoa.algorithms.voa import DVOA, DVOAConfig
from dvoa.algorithms import base as B
from dvoa.chapter6.operators import antivirus
from dvoa.algorithms.base import Budget, BudgetExhausted, Population, finish

class DVOAx(DVOA):
    """variant: intensity driven by the strong viruses' mean; reset when best improves; restart on stagnation"""
    def __init__(self, cfg, mode): super().__init__(cfg); self.mode=mode
    def run(self, problem, max_evals, rng):
        c=self.config; budget=Budget(problem,max_evals,True); pop=Population()
        intensity, prev, best = 1, np.inf, np.inf; stall=0
        try:
            for _ in range(c.n_initial): pop.add(*budget.submit(problem.random_solution(rng)))
            pop.sort()
            while True:
                s=min(c.n_strong,len(pop))
                ks=max(1,int(round(c.kick_strong/intensity)))
                new=[]
                for i in range(len(pop)):
                    g,k=(c.growth_strong,ks) if i<s else (c.growth_common,c.kick_common)
                    for _ in range(g): new.append(budget.submit(problem.perturb(pop.sols[i],k,rng)))
                for x in new: pop.add(*x)
                pop.sort()
                metric = np.mean(pop.keys[:s]) if "strong" in self.mode else np.mean(pop.keys)
                if not metric < prev: intensity+=1; stall+=1
                else: stall=0
                prev=metric
                if "reset" in self.mode and pop.keys[0] < best: intensity=1
                best=min(best,pop.keys[0])
                keep,_=antivirus(np.asarray(pop.keys),s,rng); pop.keep(keep)
                if "restart" in self.mode and stall>=c.kick_strong*2:
                    pop.truncate(s); intensity=1; stall=0; prev=np.inf
                    while len(pop)<c.n_initial:
                        pop.add(*budget.submit(problem.perturb(pop.sols[0],c.kick_common,rng)))
                    pop.sort()
                if len(pop)>c.max_population: pop.truncate(c.n_initial)
        except BudgetExhausted: pass
        return finish("x",budget,{})

cases=[("qap","tai40a",4000),("qap","sko49",4000),("qap","nug28",2800),("tsp","rd400",8000),("tsp","pr264",5000),("gap","d10200",5000),("cvrp","A-n60-k9",6000),("top","p1.4.p",3000)]
cfg=DVOAConfig(kick_strong=4,kick_common=12)
for kind,inst,ev in cases:
    try: p=load(kind,inst)
    except Exception as e: print(inst,e); continue
    out=[]
    algs=[("orig",lambda: DVOAx(cfg,"literal")),("strong",lambda: DVOAx(cfg,"strong")),("strong+reset",lambda: DVOAx(cfg,"strong reset")),
          ("strong+restart",lambda: DVOAx(cfg,"strong restart")),("ils4",lambda: make("ils",{"kick":4})),("ils12",lambda: make("ils",{"kick":12})),("ma",lambda: make("ma")),("mls",lambda: make("mls"))]
    for name,f in algs:
        v=[f().run(p,ev,np.random.default_rng(100+s)).best_value for s in range(8)]
        out.append(f"{name}={np.mean(v):.6g}")
    print(kind,inst," ".join(out),flush=True)
