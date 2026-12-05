"""Cold-start CASA: exact prerequisite-value planning on partial observed cohorts.

No missing task is counted as a failed observation. The independent Beta prior
is explicit; verified scientific claims remain the responsibility of the gate.
"""
from .acquisition import TASKS,BITS,mask,COSTS,Planner,estimates
from .candidate_review import digest
from .scientific_acquisition import SUPPORT

# These weights describe completion of an investigation, not astrophysical truth.
# Joint history/image reward avoids starving the expensive evidence combination.
BUNDLES=((("tns",),2.),(("image",),1.5),(("history",),.5),
         (("minor_planet",),1.5),(("catalogs",),.5),(("broker_crosscheck",),.5),
         (("history","image"),3.),(TASKS,3.))
class ColdStart:
    mode="partial_prerequisite"
    def __init__(self,stats,claim_stats=None):
        self.stats={t:tuple(stats.get(t,(0,0))) for t in TASKS}
        self.p=estimates(self.stats)
        self.claim_stats={c:tuple((claim_stats or {}).get(c,(0,0))) for c in SUPPORT}
        # Smoothed conditional yield of an actual verified finding, given
        # admissible prerequisites. Keep a small explicit investigation value.
        # These are acquisition weights only, not probabilities of a discovery.
        weights={"source_reality":1.5,"event_history":3.,"minor_planet_check":1.5,
                 "registry_negative":.5,"known_event":2.,"prepare_report":3.}
        bundles=[((t,),.25) for t in TASKS]
        for c,ts in SUPPORT.items():
            n,k=self.claim_stats[c]
            if not 0<=k<=n:raise ValueError("invalid claim counts")
            bundles.append((ts,weights[c]*(k+2)/(n+4)))
        self.bundles=tuple(bundles)
        self.planner=Planner(self.p,bundles=self.bundles)
        self.training_digest=digest({"mode":self.mode,"stats":self.stats,"claims":self.claim_stats,"bundles":self.bundles})
    def state(self,observed,available,*,actual_utility=0.,terminal=False):
        # Only actually validated task results are supplied by dispatcher.
        r=mask(t for t,v in observed.items() if v!="unavailable")
        a=mask(available)&~r
        return (1,r,a,0.) if not terminal else (0,r,0,float(actual_utility))
    def action_values(self,state,b):
        active,r,a,_=state
        if not active:return {}
        out={};den=sum(w for _,w in self.bundles)
        for t in TASKS:
            bit=BITS[t];c=COSTS[t]
            if not a&bit or c>b:continue
            y=self.planner._solve(r|bit,a^bit,b-c,bit,0)[0]
            n=self.planner._solve(r,a^bit,b-c,0,bit)[0]
            out[t]=(self.p[t]*y+(1-self.p[t])*n)/den
        return out
    def value(self,state,b):
        active,r,a,fixed=state
        if not active:return fixed,None
        # Normalize planning utility to [0,1] for comparable shared budgets.
        # No empirical scientific certificate is fabricated.
        val,t=self.planner._solve(r,a,b,0,0)
        return val/sum(w for _,w in self.bundles),t

def fit(db,survey,excluded,cutoff):
    if not excluded:return ColdStart({})
    qs=",".join("?" for _ in excluded)
    # First observed attempt per object/task. Exclude all current cohort
    # objects and attempts ending at/after the frozen cycle start.
    rows=db.execute(f"""SELECT r.alias,r.task,r.health FROM unified_requests r
       JOIN unified_targets u ON r.alias=u.alias
       WHERE u.survey=? AND r.alias NOT IN ({qs}) AND r.state='complete'
       AND r.health IS NOT NULL AND r.ended<? AND r.task!='sync'
       ORDER BY r.id ASC LIMIT 4096""",(survey,*excluded,cutoff))
    stats={t:[0,0] for t in TASKS};seen=set()
    for alias,task,ok in rows:
        key=(alias,task)
        if key in seen or task not in stats:continue
        seen.add(key);stats[task][0]+=1;stats[task][1]+=int(ok)
    claims={c:[0,0] for c in SUPPORT}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='unified_partial_claims'").fetchone():
        rows=db.execute(f"""SELECT p.alias,p.claim,p.verified FROM unified_partial_claims p
           JOIN unified_targets u ON p.alias=u.alias
           WHERE u.survey=? AND p.alias NOT IN ({qs}) AND p.checked<? ORDER BY p.checked,p.alias,p.claim LIMIT 4096""",(survey,*excluded,cutoff))
        seen=set()
        for alias,claim,ok in rows:
            if (alias,claim) in seen or claim not in claims:continue
            seen.add((alias,claim));claims[claim][0]+=1;claims[claim][1]+=int(ok)
    return ColdStart(stats,claims)


def record_partial(db,row,snap,results,version,at):
    from datetime import datetime,timezone
    from .review_agent import complete
    from .evidence_graph import audit
    from .scientific_acquisition import evidence_state
    now=datetime.fromtimestamp(at,timezone.utc)
    _,clean=audit(row,snap,results,version,now)
    n=0
    for claim,tasks in SUPPORT.items():
        needed=("sync",*tasks)
        if not all(t in clean and complete(clean[t]) and clean[t].get("version")==version for t in needed):continue
        subset={t:clean[t] for t in needed}
        v=evidence_state(row,snap,subset,version,now)
        verified=int(claim in v["findings"] or claim==v["terminal"])
        n+=db.execute("INSERT OR IGNORE INTO unified_partial_claims VALUES(?,?,?,?,?,?)",
                      (row["AS_alias"],version,claim,verified,at,digest(subset))).rowcount
    return n
