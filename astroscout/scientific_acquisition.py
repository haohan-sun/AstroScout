"""Decision-aware active verification using finite empirical evidence scenarios.

The policy optimizes expected verified-claim utility, not an astrophysical
posterior. Actual scientific claims always require the original reviewer.
No provider result or authorization is synthesized by the planner.
"""
from collections import Counter
from functools import lru_cache
import math
from .acquisition import TASKS,BITS,COSTS,mask

SCENARIO_SCHEMA="scientific-claim-scenario-v1"
FINDINGS=("source_reality","event_history","minor_planet_check","registry_negative")
TERMINAL=("known_event","prepare_report")

def evidence_state(row,snapshot,results,version,now,*,graph_clean=None):
    """Return task semantics and actual claim support from the current evidence."""
    from .evidence_graph import audit
    from .scientific_assessment import _assess_base
    from .candidate_review import decide
    from .review_agent import complete
    from .temporal_witness import canonical_rows
    graph,clean=graph_clean if graph_clean is not None else audit(row,snapshot,results,version,now)
    valid_snapshot=snapshot
    if graph.get("temporal_witness") is not None:
        rows,_=canonical_rows(snapshot.get("rows",[]))
        valid_snapshot=dict(snapshot,rows=rows,review=dict(snapshot.get("review") or {},
            strongest_evolution=graph["temporal_witness"]["strongest_evolution"]))
    a=_assess_base(row,valid_snapshot,clean,version,now)
    checks=a["checks"]
    decision=decide(row,snapshot,a,now=now)
    states={k:v["state"] for k,v in checks.items()}
    tokens={}
    for t in TASKS:
        if t not in results:continue
        if t not in clean or not complete(clean[t]):
            tokens[t]="unavailable";continue
        r=clean[t]
        if t=="tns":
            tokens[t]={"same_event":"known","no_match":"negative"}.get(states.get("tns"),"ambiguous")
        elif t=="image":
            tokens[t]="supported" if states.get("image")=="point_source_verified" else "ambiguous"
        elif t=="history":
            tokens[t]="activity" if "earlier_signal_requires_interpretation" in a["notes"] else (
                "quiet" if states.get("non_detection")=="verified" else "ambiguous")
        elif t=="minor_planet":
            tokens[t]="negative" if states.get("minor_planet")=="no_match_verified" else "ambiguous"
        elif t=="catalogs":
            from .data.scientific_lookup import milliquas_snapshot_negative
            response=r.get("response",{})
            def negative(name):
                items=response.get(name,[])
                return isinstance(items,list) and any(isinstance(x,dict) and ((x.get("state")=="no_match" and not x.get("truncated")) or
                    (name=="milliquas" and milliquas_snapshot_negative(x))) for x in items)
            tokens[t]="negative" if isinstance(response,dict) and all(negative(k) for k in ("vsx","gaia","simbad","milliquas")) else "ambiguous"
        else:tokens[t]="supported" if r.get("state")=="complete" else "ambiguous"
    findings=[]
    if states.get("image")=="point_source_verified":findings.append("source_reality")
    if states.get("history")=="event_verified":findings.append("event_history")
    if states.get("minor_planet")=="no_match_verified":findings.append("minor_planet_check")
    if states.get("tns")=="no_match":findings.append("registry_negative")
    if decision["decision"] in ("confirmed_external_report","confirmed_our_report"):terminal="known_event"
    elif decision["report_allowed"] and all(complete(clean.get(t,{})) for t in ("sync",*TASKS)):terminal="prepare_report"
    else:terminal=None
    return {"tokens":tokens,"findings":findings,"terminal":terminal,"blocked":graph["retry_tasks"]}

# Each certificate is the subset required by the current narrow transient
# reviewer. The extraction function checks the actual subset, rather than
# assuming that a successful provider response is a scientific finding.
SUPPORT={"source_reality":("image",),"event_history":("image","history"),
         "minor_planet_check":("minor_planet",),"registry_negative":("tns",),
         "known_event":("tns",),"prepare_report":TASKS}

def extract_scenario(row,snapshot,results,version,now):
    """Only complete attempted traces; unattempted tasks are not failures."""
    if not all(t in results for t in ("sync",*TASKS)):raise ValueError("full attempted trace required")
    full=evidence_state(row,snapshot,results,version,now)
    claims=full["findings"]+([full["terminal"]] if full["terminal"] else [])
    certs=[]
    for c in claims:
        ts=SUPPORT[c]
        sub={t:results[t] for t in ("sync",*ts)}
        v=evidence_state(row,snapshot,sub,version,now)
        if c in v["findings"] or c==v["terminal"]:certs.append((c,mask(ts)))
        else:raise ValueError("certificate subset failed actual gate: "+c)
    return {"tokens":[full["tokens"][t] for t in TASKS],"certificates":certs}

def claim_utility(certs,observed_mask):
    # Terminal decisions supersede partial findings; otherwise each of four
    # distinct scientific questions is worth 1/8. A cost penalty is separate.
    covered={c for c,m in certs if m&observed_mask==m}
    return 1. if covered.intersection(TERMINAL) else .125*len(covered.intersection(FINDINGS))

class CertificatePlanner:
    """Exact finite-scenario tree; independent of actual release permission.

    Context consists of observed categorical task outcomes. A static
    open-loop replan baseline optimizes a subset under the same model.
    Unseen outcomes explicitly return no model support to the caller.
    """
    def __init__(self,scenarios,costs=None,price=.01):
        self.costs=dict(COSTS if costs is None else costs)
        if set(self.costs)!=set(TASKS) or any(type(x) is not int or not 1<=x<=100 for x in self.costs.values()):
            raise ValueError("invalid costs")
        if not math.isfinite(price) or price<0:raise ValueError("invalid price")
        self.price=float(price)
        if not 1<=len(scenarios)<=2000:raise ValueError("bounded full scenario cohort required")
        counts=Counter()
        for r in scenarios:
            tok=tuple(r["tokens"]);cert=tuple(sorted(tuple(x) for x in r["certificates"]))
            if len(tok)!=len(TASKS) or any(not isinstance(x,str) or not x for x in tok):raise ValueError("invalid tokens")
            if any(c not in SUPPORT or type(m) is not int or m!=mask(SUPPORT[c]) for c,m in cert):raise ValueError("invalid certificates")
            counts[tok,cert]+=1
        self.rows=tuple(counts);self.weights=tuple(counts[k] for k in self.rows)
        self.all=(1<<len(self.rows))-1
        self.n=len(scenarios)
        self.partition={}
        for j,t in enumerate(TASKS):
            for i,(tok,_) in enumerate(self.rows):
                key=(t,tok[j]);self.partition[key]=self.partition.get(key,0)|(1<<i)
        self.groups={t:[v for (k,_),v in self.partition.items() if k==t] for t in TASKS}
        self.u=tuple(tuple(claim_utility(c,m) for m in range(64)) for _,c in self.rows)
        self._mass=lru_cache(maxsize=200000)(self._mass_impl)
        self._value=lru_cache(maxsize=200000)(self._value_impl)
        self._solve=lru_cache(maxsize=200000)(self._solve_impl)

    def _indices(self,s):
        while s:
            bit=s&-s;yield bit.bit_length()-1;s^=bit

    def _mass_impl(self,s):return sum(self.weights[i] for i in self._indices(s))

    def _value_impl(self,s,seen):
        return sum(self.weights[i]*self.u[i][seen] for i in self._indices(s))/self._mass(s)

    def _solve_impl(self,s,seen,available,budget):
        best=self._value(s,seen);choice=None
        for t in TASKS:
            bit=BITS[t];c=self.costs[t]
            if not available&bit or c>budget:continue
            mass=self._mass(s)
            v=-self.price*c
            for group in self.groups[t]:
                subset=s&group
                if subset:
                    x,_=self._solve(subset,seen|bit,available^bit,budget-c)
                    v+=self._mass(subset)/mass*x
            if v>best+1e-12:best,choice=v,t
        return best,choice

    def choose(self,observed,available,budget,method="adaptive"):
        if type(budget) is not int or budget<0:raise ValueError("invalid budget")
        if any(t not in BITS or not isinstance(v,str) for t,v in observed.items()):raise ValueError("invalid observations")
        s=self.all
        for t,v in observed.items():s&=self.partition.get((t,v),0)
        if not s:return None,{"state":"out_of_support","matching_traces":0}
        seen=mask(observed);a=mask(available)&~seen
        base=self._value(s,seen)
        if method=="adaptive":
            value,t=self._solve(s,seen,a,budget)
        elif method=="open_loop":
            # Best expected fixed subset, replanned after each observation.
            value,t=base,None
            subset=a
            while subset:
                ts=[k for k in TASKS if subset&BITS[k]]
                cost=sum(self.costs[k] for k in ts)
                if cost<=budget:
                    v=self._value(s,seen|subset)-self.price*cost
                    if v>value+1e-12:value,t=v,min(ts,key=lambda k:self.costs[k])
                subset=(subset-1)&a
        elif method=="greedy":
            value,t=base,None
            best=0.
            for k in TASKS:
                c=self.costs[k]
                if a&BITS[k] and c<=budget:
                    v=self._value(s,seen|BITS[k])-self.price*c
                    gain=(v-base)/c
                    if gain>best+1e-12:best,value,t=gain,v,k
        else:raise ValueError("unknown method")
        return t,{"state":"supported","matching_traces":self._mass(s),"expected_net_utility":value,
                  "current_expected_utility":base,"mode":method}
