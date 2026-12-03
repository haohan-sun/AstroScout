"""Bounded adaptive evidence acquisition over task-resolution bundles.

Planning probabilities describe successful retrieval and admissibility, never
astrophysical truth. Fixed per-action cost tokens are not measured time or money.
The exact solver is optimal only for its specified fixed outcome distribution,
one attempt per task, additive terminal bundle utility and integer budget.
A finite joint outcome model can represent shared provider availability.
"""
from functools import lru_cache
import math

TASKS=("tns","broker_crosscheck","history","image","minor_planet","catalogs")
COSTS={"tns":2,"broker_crosscheck":2,"history":3,"image":6,"minor_planet":4,"catalogs":5}
# Utility of resolving prerequisites, not evidence for a positive scientific claim.
BUNDLES=((("tns",),2.),(("history",),1.),(("image",),1.),
         (("minor_planet",),1.),(("catalogs",),1.),(("broker_crosscheck",),1.),
         (("history","image"),4.),
         (("history","image","minor_planet","catalogs","broker_crosscheck"),5.),
         (TASKS,8.))
BITS={t:1<<i for i,t in enumerate(TASKS)}

def mask(tasks):
    return sum(BITS[t] for t in set(tasks))

def estimates(stats):
    """Smoothed empirical resolution estimates, excluding current object.

    These are planning scores, not calibrated probabilities. Small samples
    retain a neutral prior; capped estimates avoid deterministic assumptions.
    """
    out={}
    for t in TASKS:
        n,k=stats.get(t,(0,0))
        if not (type(n) is int and type(k) is int and 0<=k<=n):
            raise ValueError("invalid resolution statistics")
        out[t]=min(.95,max(.05,(k+2)/(n+4)))
    return out

class Planner:
    def __init__(self,probabilities,costs=None,bundles=BUNDLES,scenarios=None):
        self.costs=dict(COSTS if costs is None else costs)
        self.p=dict(probabilities)
        if set(self.costs)!=set(TASKS) or set(self.p)!=set(TASKS):
            raise ValueError("invalid task model")
        if any(type(c) is not int or not 1<=c<=100 for c in self.costs.values()):
            raise ValueError("invalid cost")
        if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=1 for v in self.p.values()):
            raise ValueError("invalid probability")
        self.bundles=tuple((mask(ts),float(w)) for ts,w in bundles)
        if any(not m or not math.isfinite(w) or w<0 for m,w in self.bundles):
            raise ValueError("invalid utility")
        self.scenarios=None
        if scenarios is not None:
            if len(scenarios)!=1<<len(TASKS) or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in scenarios):
                raise ValueError("joint model requires positive weights for every scenario")
            self.scenarios=tuple(float(x)/sum(scenarios) for x in scenarios)
        self._conditional=lru_cache(maxsize=None)(self._conditional_impl)
        self._solve=lru_cache(maxsize=None)(self._solve_impl)
    def _conditional_impl(self,bit,yes,no):
        if self.scenarios is None:return self.p[TASKS[bit.bit_length()-1]]
        matching=[(m,w) for m,w in enumerate(self.scenarios) if m&yes==yes and not m&no]
        den=sum(w for m,w in matching)
        if not den:raise ValueError("inconsistent observed outcomes")
        return sum(w for m,w in matching if m&bit)/den
    def utility(self,resolved):
        return sum(w for m,w in self.bundles if resolved&m==m)
    def _solve_impl(self,resolved,available,budget,yes,no):
        best=self.utility(resolved);action=None
        for t in TASKS:
            bit=BITS[t];cost=self.costs[t]
            if not available&bit or cost>budget:continue
            remaining=available^bit
            prob=self._conditional(bit,yes,no)
            success,_=self._solve(resolved|bit,remaining,budget-cost,yes|bit,no)
            failure,_=self._solve(resolved,remaining,budget-cost,yes,no|bit)
            value=prob*success+(1-prob)*failure
            if value>best+1e-12:
                best,action=value,t
        return best,action
    def choose(self,resolved,available,budget,policy="exact",observed=None):
        if type(budget) is not int or budget<0:raise ValueError("invalid budget")
        a=mask(available);r=mask(resolved);a&=~r
        observed=observed or {}
        if any(t not in BITS or type(v) is not bool for t,v in observed.items()):
            raise ValueError("invalid observed outcomes")
        yes=mask(t for t,v in observed.items() if v)
        no=mask(t for t,v in observed.items() if not v)
        a&=~(yes|no)
        if policy=="exact":
            value,t=self._solve(r,a,budget,yes,no)
            return t,value
        candidates=[t for t in TASKS if a&BITS[t] and self.costs[t]<=budget]
        if not candidates:return None,self.utility(r)
        if policy=="fixed":t=candidates[0]
        elif policy=="cheap":t=min(candidates,key=lambda t:self.costs[t])
        elif policy=="greedy":
            t=max(candidates,key=lambda t:self._conditional(BITS[t],yes,no)*(self.utility(r|BITS[t])-self.utility(r))/self.costs[t])
        elif policy=="success_cost":t=max(candidates,key=lambda t:self._conditional(BITS[t],yes,no)/self.costs[t])
        else:raise ValueError("unknown acquisition policy")
        return t,self.utility(r)


def fit_cohorts(masks):
    # Every record represents a full, nonbudgeted first round for one object/version.
    # Symmetric pseudocounts with total mass 4 avoid zero-support conditioning.
    counts=[4./(1<<len(TASKS))]*(1<<len(TASKS))
    stats={t:[0,0] for t in TASKS}
    for m in masks:
        if type(m) is not int or not 0<=m<len(counts):raise ValueError("invalid cohort mask")
        counts[m]+=1
        for t in TASKS:
            stats[t][0]+=1;stats[t][1]+=int(bool(m&BITS[t]))
    return estimates({t:tuple(v) for t,v in stats.items()}),counts


def model_selection(cohorts):
    # Input order is oldest to newest; hold out the most recent fifth.
    # A heuristic predictive check, not a scientific-risk guarantee.
    p,weights=fit_cohorts(cohorts)
    if len(cohorts)<30:
        return p,None,{"reason":"insufficient_full_cohorts","n":len(cohorts)}
    n=max(6,len(cohorts)//5)
    pp,ww=fit_cohorts(cohorts[:-n])
    den=sum(ww)
    def independent_mass(m):
        return math.prod(pp[t] if m&BITS[t] else 1-pp[t] for t in TASKS)
    li=-sum(math.log(independent_mass(m)) for m in cohorts[-n:])/n
    lj=-sum(math.log(ww[m]/den) for m in cohorts[-n:])/n
    use=lj+.02<li
    return p,weights if use else None,{"reason":"heldout_joint_improvement" if use else "heldout_independent_fallback",
                                      "n":len(cohorts),"validation_n":n,
                                      "independent_log_loss":li,"joint_log_loss":lj}
