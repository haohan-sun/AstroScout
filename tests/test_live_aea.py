import json,sqlite3
from astroscout.live_aea import LiveExpectedPolicy,context,fit
from astroscout.acquisition import TASKS,COSTS
from astroscout.casa_cold_start import ColdStart
from astroscout.unified_runtime import UnifiedRuntime
from astroscout.bot_runtime import Store
from test_unified_runtime import populate,adapter,AT

def test_conditional_prediction_and_unobserved_not_negative():
    rows=[(str(i),"history",context({"tns":"known" if i<20 else "negative"}),"activity" if i<20 else "quiet") for i in range(40)]
    p=LiveExpectedPolicy(rows)
    a=dict(p.distribution("history",context({"tns":"known"})))
    b=dict(p.distribution("history",context({"tns":"negative"})))
    assert a["activity"]>b["activity"] and b["quiet"]>a["quiet"]
    assert abs(sum(a.values())-1)<1e-10
    assert dict(p.distribution("image",()))==dict(LiveExpectedPolicy().distribution("image",()))
    assert p.scores({},TASKS,1)=={}
    assert p.scores({"history":"activity"},["history"],3)==p.scores({"history":"quiet"},["history"],3)

def test_casa_regret_bound_and_actual_action_change():
    # Explicit equal scientific-value choices; informative observed outcomes
    # distinguish the two, without claiming an astronomical classification.
    class Equal:
        def value(self,state,b):return (0.1,None) if b==0 else (0.5,"tns")
        def action_values(self,state,b):return {"tns":.5,"broker_crosscheck":.49,"history":.3}
    rows=[(str(i),"tns",(),"unavailable") for i in range(50)]
    rows += [(str(i),"broker_crosscheck",(),"supported") for i in range(50)]
    p=LiveExpectedPolicy(rows)
    t,r=p.select({},["tns","broker_crosscheck","history"],3,Equal(),(1,0,0,0),"tns")
    assert t=="broker_crosscheck" and "history" not in r["eligible"]
    assert r["casa_values"][t]>=.5-.05*(.5-.1)
    m=ColdStart({});s=m.state({},TASKS)
    for b in range(1,23):
        vals=m.action_values(s,b);v,t=m.value(s,b)
        if t:assert abs(vals[t]-v)<1e-10 and abs(max(vals.values())-v)<1e-10

def test_live_default_records_decisions_and_excludes_active(tmp_path):
    store=Store(tmp_path);cases=populate(store,3);u=UnifiedRuntime(store)
    r=u.run(1,12,1,adapter(cases),at=AT)
    assert r["aea_modes"]["rubin"]["training_observations"]==0
    assert r["aea_decisions"]>0,r
    assert any(x.get("aea",{}).get("chosen")==x["task"] for x in r["trace"])
    n=store.db.execute("SELECT count(*) FROM unified_aea_observations").fetchone()[0]
    assert n>0
    alias=u.members(1)[0]["alias"]
    assert len(fit(store.db,"rubin",[alias],AT+1).rows)==0
    assert len(fit(store.db,"rubin",[],AT).rows)==0
    assert len(fit(store.db,"rubin",[],AT+1).rows)>0
    before=store.db.execute("SELECT count(*) FROM unified_requests").fetchone()[0]
    resumed=u.run(1,12,1,adapter(cases),at=AT+1)
    assert resumed["aea_modes"]==r["aea_modes"]
    assert store.db.execute("SELECT count(*) FROM unified_requests").fetchone()[0]==before
    r2=u.run(2,12,1,adapter(cases),at=AT+2)
    assert r2["aea_modes"]["rubin"]["training_observations"]>0
    assert not r2["report_allowed"] and r2["remaining"]>=0
    store.close()
