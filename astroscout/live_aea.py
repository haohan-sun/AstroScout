"""Native-task expected-value AEA for live scientific acquisition.

Unlike the archived BTS classifier, this policy learns the distribution of
audited task outcomes, conditional on already observed evidence. It optimizes
expected information acquisition, never classification or report authorization.
No missing task becomes a negative label. The frozen policy is survey-specific.
"""
from collections import Counter
from functools import lru_cache
import math,json
from .acquisition import TASKS,COSTS
from .candidate_review import digest

OUTCOMES={
 "tns":("known","negative","ambiguous","unavailable"),
 "broker_crosscheck":("supported","ambiguous","unavailable"),
 "history":("activity","quiet","ambiguous","unavailable"),
 "image":("supported","ambiguous","unavailable"),
 "minor_planet":("negative","ambiguous","unavailable"),
 "catalogs":("negative","ambiguous","unavailable"),
}
# Neutral mass: half on scientifically informative outcomes, quarter each on
# ambiguous and unavailable. No prior asserts the target is a new discovery.
def context(tokens):
    return tuple((t,tokens[t]) for t in TASKS if tokens.get(t) in OUTCOMES[t])

class LiveExpectedPolicy:
    mode="native_expected_value"
    def __init__(self,rows=()):
        self.rows=tuple((str(alias),task,tuple(before),outcome) for alias,task,before,outcome in rows)
        for _,t,c,o in self.rows:
            if t not in OUTCOMES or o not in OUTCOMES[t] or context(dict(c))!=c or t in dict(c):
                raise ValueError("invalid AEA observation")
        self.by={t:tuple(r for r in self.rows if r[1]==t) for t in TASKS}
        self.training_digest=digest({"schema":"live-aea-v1","rows":self.rows,"horizon":2,"regret":.05,"price":.01})
        self.distribution=lru_cache(maxsize=8192)(self._distribution)
        self._value=lru_cache(maxsize=8192)(self._value_impl)
    def _distribution(self,task,ctx):
        outcomes=OUTCOMES[task]
        prior={o:2./(len(outcomes)-2) if o not in ("ambiguous","unavailable") else 1. for o in outcomes}
        global_counts=Counter(r[3] for r in self.by[task])
        den=sum(prior.values())+sum(global_counts.values())
        base={o:(prior[o]+global_counts[o])/den for o in outcomes}
        # Condition only on evidence present before the historical action.
        # Shrink sparse context strata to the survey/task marginal.
        current=dict(ctx);local=Counter()
        for _,_,before,o in self.by[task]:
            past=dict(before)
            shared=set(current)&set(past)
            if shared and all(current[k]==past[k] for k in shared):
                local[o]+=len(shared)/max(1,len(current))
        total=4+sum(local.values())
        return tuple((o,(4*base[o]+local[o])/total) for o in outcomes)
    def _reward(self,distribution,outcome):
        if outcome in ("ambiguous","unavailable"):return 0.
        p=dict(distribution)[outcome]
        # Resolution plus bounded surprisal of an admissible outcome.
        return 1.+min(3.,-math.log2(max(p,1e-9)))/3.
    def _action(self,ctx,available,budget,task,depth):
        ctx=tuple(x for x in ctx if x[0]!=task)
        d=self.distribution(task,ctx);left=tuple(t for t in available if t!=task)
        q=-.01*COSTS[task]
        for o,p in d:
            new=context({**dict(ctx),task:o})
            q+=p*(self._reward(d,o)+self._value(new,left,budget-COSTS[task],depth-1))
        return q
    def _value_impl(self,ctx,available,budget,depth):
        if depth<=0:return 0.
        return max([0.]+[self._action(ctx,available,budget,t,depth) for t in available if COSTS[t]<=budget])
    def scores(self,tokens,available,budget):
        # A retry can replace a previously ambiguous or unavailable token.
        # Never condition the prediction of an action on its own old outcome.
        ctx=context(tokens);aa=tuple(t for t in TASKS if t in available and COSTS[t]<=budget)
        return {t:self._action(tuple(x for x in ctx if x[0]!=t),aa,budget,t,2) for t in aa}
    def select(self,tokens,available,budget,model,state,default):
        # CASA remains the primary objective. Allow AEA to choose among
        # positive-value actions with <=5% loss of the best incremental CASA value.
        if default not in available or model is None or state is None or not state[0] or not hasattr(model,"action_values"):
            return default,None
        vals=model.action_values(state,budget)
        vals={t:v for t,v in vals.items() if t in available and COSTS[t]<=budget}
        base=model.value(state,0)[0]
        if default not in vals:return default,None
        best=vals[default]
        if best<=base+1e-12:return default,None
        eligible=[t for t,v in vals.items() if v>base+1e-12 and v>=best-.05*(best-base)-1e-12]
        if not eligible:return default,None
        scores=self.scores(tokens,available,budget)
        chosen=max(eligible,key=lambda t:(scores[t],vals[t],-TASKS.index(t)))
        return chosen,{"mode":self.mode,"training_observations":len(self.rows),"training_digest":self.training_digest,
                       "casa_default":default,"chosen":chosen,"eligible":eligible,
                       "casa_values":vals,"casa_baseline":base,"aea_values":scores,"budget":budget}

def fit(db,survey,excluded,cutoff):
    # Only actual, completed task observations; same-object attempts are not
    # independent samples. Current targets and post-cutoff records excluded.
    excluded=set(excluded);rows=[];seen=set()
    for alias,t,raw,o in db.execute("""SELECT alias,task,context,outcome FROM unified_aea_observations
        WHERE survey=? AND observed_at<? ORDER BY request_id ASC LIMIT 8192""",(survey,cutoff)):
        if alias in excluded or (alias,t) in seen:continue
        c=context(json.loads(raw))
        rows.append((alias,t,c,o));seen.add((alias,t))
    return LiveExpectedPolicy(rows)
