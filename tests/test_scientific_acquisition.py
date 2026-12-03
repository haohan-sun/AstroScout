import copy
from astroscout.acquisition import TASKS,mask
from astroscout.scientific_acquisition import CertificatePlanner,extract_scenario,claim_utility
from scripts.benchmark_evidence_revision import fixture,NOW

def test_actual_certificate_extraction():
    row,s,r,v=fixture()
    x=extract_scenario(row,s,r,v,NOW)
    assert ("prepare_report",mask(TASKS)) in x["certificates"]
    assert ("event_history",mask(("image","history"))) in x["certificates"]
    r["tns"]={"state":"unavailable","version":v,"checked_utc":NOW.isoformat()}
    x=extract_scenario(row,s,r,v,NOW)
    assert not any(c=="prepare_report" for c,m in x["certificates"])
    assert x["tokens"][0]=="unavailable"

def test_dependency_and_support():
    row,s,r,v=fixture()
    x=extract_scenario(row,s,r,v,NOW)
    m=CertificatePlanner([x],price=.01)
    assert m.choose({},TASKS,0)[0] is None
    assert m.choose({"tns":"unseen"},TASKS,22)[1]["state"]=="out_of_support"
    assert m.choose({"tns":"negative"},TASKS,20)[0] is not None
    assert claim_utility([("event_history",mask(("image","history")))],mask(("history",)))==0
    assert claim_utility([("event_history",mask(("image","history")))],mask(("image","history")))==.125

def test_small_exact_decision_tree():
    from functools import lru_cache
    # A cheap registry query partitions two different scientific paths.
    row,s,r,v=fixture()
    a=extract_scenario(row,s,r,v,NOW)
    q=copy.deepcopy(r)
    q["tns"].update(state="match",response={"authority":"official_api","attempts":[{
        "provider":"tns_authenticated","state":"match","checked_utc":NOW.isoformat(),
        "query_ra_deg":s["position"]["ra_deg"],"query_dec_deg":s["position"]["dec_deg"],
        "radius_arcsec":10,"sha256":"d"*64,
        "results":[{"objname":"AT 2026abc","internal_names":[row["object_id"]]}]}]})
    b=extract_scenario(row,s,q,v,NOW)
    assert ("known_event",mask(("tns",))) in b["certificates"]
    model=CertificatePlanner([a,b],price=.01)
    data=[a,b]
    @lru_cache(None)
    def brute(ids,seen,remaining,budget):
        value=sum(claim_utility(data[i]["certificates"],seen) for i in ids)/len(ids)
        for t in remaining:
            c=model.costs[t]
            if c>budget:continue
            groups={}
            for i in ids:groups.setdefault(data[i]["tokens"][TASKS.index(t)],[]).append(i)
            z=-model.price*c+sum(len(g)/len(ids)*brute(tuple(g),seen|mask([t]),tuple(x for x in remaining if x!=t),budget-c) for g in groups.values())
            value=max(value,z)
        return value
    for budget in (2,8,16,22):
        _,meta=model.choose({},TASKS,budget)
        assert abs(meta["expected_net_utility"]-brute((0,1),0,TASKS,budget))<1e-12


def test_real_tns_receipt_schema_and_conflicts():
    from astroscout.scientific_assessment import official_tns_identity
    row,s,r,v=fixture()
    attempt={"provider":"tns_authenticated","state":"match","checked_utc":NOW.isoformat(),
        "query_ra_deg":s["position"]["ra_deg"],"query_dec_deg":s["position"]["dec_deg"],
        "radius_arcsec":10,"sha256":"d"*64,
        "results":[{"objname":"AT 2026abc","internal_names":[row["object_id"]]}]}
    detail={"authority":"official_api","attempts":[attempt]}
    assert official_tns_identity(row["object_id"],detail,s,NOW)=="AT 2026abc"
    assert official_tns_identity(row["object_id"],dict(detail,attempts=[]),s,NOW) is None
    attempt["results"].append({"objname":"AT 2026def","internal_names":[row["object_id"]]})
    assert official_tns_identity(row["object_id"],detail,s,NOW) is None
    attempt["results"].pop()
    attempt["query_ra_deg"]+=.1
    assert official_tns_identity(row["object_id"],detail,s,NOW) is None


def test_persistent_full_trace_collection(tmp_path):
    from datetime import datetime,timezone
    from astroscout.bot_runtime import Store
    from astroscout.review_agent import review_one
    from astroscout import candidate_review as policy
    now=datetime.now(timezone.utc)
    row,s,r,v=fixture(now=now)
    def adapter(t,row,snap):
        return {"state":"complete","snapshot":copy.deepcopy(s)} if t=="sync" else copy.deepcopy(r[t])
    result=review_one(row,tmp_path,adapter,rounds=1)
    obs=result["scientific_acquisition_observation"]
    assert obs["scenario_digest"]==policy.digest(obs["scenario"])
    assert obs["version"]==v
    budgeted=review_one(row,tmp_path,adapter,rounds=1,acquisition_budget=4)
    assert "scientific_acquisition_observation" not in budgeted
    store=Store(tmp_path/"state")
    try:
        with store.db:store._register(row,"archive",0.)
        store.finish(row["AS_alias"],result,at=1.)
        store.finish(row["AS_alias"],result,at=2.)
        assert len(store.scientific_cohorts("other","Rubin",at=3.))==1
        assert not store.scientific_cohorts(row["AS_alias"],"Rubin",at=3.)
        assert not store.scientific_cohorts("other","ZTF",at=3.)
        assert not store.scientific_cohorts("other","Rubin",at=.5)
    finally:store.close()
    store=Store(tmp_path/"state")
    try:
        assert policy.digest(store.scientific_cohorts("other","Rubin",at=3.))==policy.digest([obs["scenario"]])
    finally:store.close()
