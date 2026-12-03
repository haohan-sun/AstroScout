"""Rectangular ambiguity-aware planning for task retrieval, not scientific risk.

The interval hull represents a deliberately specified family of conditional
models. It is not a confidence interval or a guarantee under arbitrary shift.
"""
from functools import lru_cache
from .acquisition import Planner,TASKS,BITS,fit_cohorts,model_selection
import math

class RobustPlanner(Planner):
    def __init__(self,models,costs=None,bundles=None,epsilon=.05):
        if not models or not math.isfinite(epsilon) or not 0<=epsilon<1:
            raise ValueError("invalid ambiguity model")
        kw={} if bundles is None else {"bundles":bundles}
        super().__init__(models[0].p,costs,**kw)
        self.models=tuple(models);self.epsilon=float(epsilon)
        self.interval=lru_cache(maxsize=None)(self._interval)
    def _interval(self,bit,yes,no):
        ps=[m._conditional(bit,yes,no) for m in self.models]
        # epsilon contamination at the conditional transition level.
        return (1-self.epsilon)*min(ps),(1-self.epsilon)*max(ps)+self.epsilon
    def _solve_impl(self,resolved,available,budget,yes,no):
        best=self.utility(resolved);action=None
        for t in TASKS:
            bit=BITS[t];c=self.costs[t]
            if not available&bit or c>budget:continue
            rest=available^bit
            a,_=self._solve(resolved|bit,rest,budget-c,yes|bit,no)
            b,_=self._solve(resolved,rest,budget-c,yes,no|bit)
            lo,hi=self.interval(bit,yes,no)
            q=lo if a>=b else hi
            val=q*a+(1-q)*b
            if val>best+1e-12:best,action=val,t
        return best,action

def build(cohorts,epsilon=.05,recent_n=32):
    if type(recent_n) is not int or recent_n<8:raise ValueError("invalid recent window")
    p,w=fit_cohorts(cohorts)
    models=[Planner(p)]
    _,selected,meta=model_selection(cohorts)
    if selected is not None:models.append(Planner(p,scenarios=selected))
    if len(cohorts)>recent_n:
        pr,wr=fit_cohorts(cohorts[-recent_n:])
        models.append(Planner(pr))
        # Recent joint model only with sufficient observations and a held-out check.
        _,rw,_=model_selection(cohorts[-recent_n:])
        if rw is not None:models.append(Planner(pr,scenarios=rw))
    return RobustPlanner(models,epsilon=epsilon),{
        "model_count":len(models),"epsilon":epsilon,"recent_n":min(len(cohorts),recent_n),
        "global_selection":meta,"scope":"conditional ambiguity envelope; no statistical coverage guarantee"}

def recent(cohorts,recent_n=32):
    p,w,meta=model_selection(cohorts[-recent_n:])
    return Planner(p,scenarios=w)
