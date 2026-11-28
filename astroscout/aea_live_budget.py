"""Cost-aware execution of independent live evidence providers.

This layer accepts a utility function; it is not a trained classifier. Planning
uses empirical latency quantiles, execution charges measured wall time. A
network call can exceed its estimate, so this is a soft wall-clock budget.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,time
from typing import Callable,Mapping
import numpy as np

@dataclass(frozen=True)
class ProviderCost:
    seconds:float
    success_probability:float
    n:int
    def __post_init__(self):
        if not math.isfinite(self.seconds) or self.seconds<=0 or not 0<=self.success_probability<=1 or self.n<1:
            raise ValueError("invalid provider cost")

def estimate_costs(records,quantile=.9):
    if not 0<=quantile<=1:raise ValueError("invalid quantile")
    groups={}
    for r in records:
        # Original cold calls, not the duration of reading a verified cache.
        if r.get("cache_hit") or "seconds" not in r:continue
        s=float(r["seconds"])
        if math.isfinite(s) and s>0:groups.setdefault(r["action"],[]).append(r)
    return {k:ProviderCost(float(np.quantile([float(r["seconds"]) for r in v],quantile)),
                           (1+sum(r.get("status") in {"ok","no_match"} for r in v))/(2+len(v)),len(v))
            for k,v in groups.items()}

def run_budgeted(providers:Mapping[str,Callable[[],dict]],costs:Mapping[str,ProviderCost],
                 utility:Callable[[str,dict],float],seconds:float,penalty=.025,clock=time.perf_counter):
    if not math.isfinite(seconds) or seconds<0 or not math.isfinite(penalty) or penalty<0:raise ValueError("invalid budget")
    start=clock();evidence={};trace=[];stop="no_eligible_positive_utility"
    while True:
        remaining=max(0.,seconds-(clock()-start))
        eligible=[]
        for name,fn in providers.items():
            if name in evidence or name not in costs:continue
            c=costs[name]
            if c.seconds>remaining:continue
            u=float(utility(name,dict(evidence)))
            score=c.success_probability*u-penalty*c.seconds
            if math.isfinite(score) and score>0:eligible.append((score,name,u))
        if not eligible:break
        score,name,u=max(eligible,key=lambda x:(x[0],x[1]));t=clock()
        try:
            result=providers[name]()
            if result.get("status") not in {"ok","no_match","failed","no_coverage"}:raise ValueError("invalid response status")
        except Exception as e:result={"status":"failed","error":type(e).__name__+": "+str(e)}
        duration=max(0.,clock()-t);evidence[name]=result
        trace.append({"action":name,"status":result["status"],"estimated_seconds":costs[name].seconds,
                      "estimated_success_probability":costs[name].success_probability,"utility":u,"score":score,
                      "wall_seconds":duration,"cache_hit":bool(result.get("cache_hit")),
                      "network_bytes":0 if result.get("cache_hit") else result.get("bytes"),"response":result})
        if clock()-start>=seconds:
            stop="wall_budget_reached";break
    spent=max(0.,clock()-start)
    return {"planned_seconds":seconds,"wall_seconds":spent,"remaining_seconds":max(0.,seconds-spent),
            "overrun_seconds":max(0.,spent-seconds),"stop_reason":stop,"actions":trace,
            "budget_kind":"empirical latency planning; not a hard deadline"}
