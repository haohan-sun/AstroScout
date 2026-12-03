import copy,json
from datetime import datetime,timezone
import pytest
from astroscout.bot_runtime import Store
from astroscout.unified_runtime import UnifiedRuntime,COST,load
from astroscout import review_agent as review
from astroscout import candidate_review as policy
from scripts.benchmark_evidence_revision import fixture

AT=datetime(2026,12,3,tzinfo=timezone.utc).timestamp()
def populate(store,n=4):
    cases={}
    with store.db:
        for i in range(n):
            row,s,r,v=fixture(i,datetime.fromtimestamp(AT,timezone.utc))
            row=dict(row,AS_alias=f"AS-{i+1:03d}",folder=f"AS-{i+1:03d}_"+row["object_id"])
            store._register(row,"archive",0)
            cases[row["AS_alias"]]=(row,s,r,v)
    return cases
def adapter(cases):
    def get(task,row,snapshot):
        _,s,r,v=cases[row["AS_alias"]]
        return {"state":"complete","snapshot":copy.deepcopy(s)} if task=="sync" else copy.deepcopy(r[task])
    return get
def test_restart_reservation_budget_and_stale_receipt(tmp_path):
    s=Store(tmp_path);cases=populate(s)
    u=UnifiedRuntime(s);u.open(10,8,2,AT)
    a=u.members(10)[0]["alias"]
    rid=u.reserve(10,a,"sync",AT)
    with pytest.raises(ValueError):u.reserve(10,next(x["alias"] for x in u.members(10) if x["alias"]!=a),"sync",AT)
    s.close()
    s=Store(tmp_path);u=UnifiedRuntime(s)
    assert u.recover(AT+1)==1 and u.remaining(10)==7
    assert u.reserve(10,a,"sync",AT+1) is None
    assert not u.finish(rid,{"state":"complete","snapshot":cases[a][1]},AT+2)
    with pytest.raises(ValueError):u.open(10,9,2,AT)
    result=u.run(10,8,2,adapter(cases),at=AT+2,models={})
    assert result["remaining"]>=0
    assert all(x["alias"]!=a for x in result["trace"])
    assert s.db.execute("SELECT count(*) FROM outbox").fetchone()[0]==0
    assert all(x[0]=="unreviewed" for x in s.db.execute("SELECT grade FROM targets"))
    s.close()

def test_version_change_clears_old_evidence(tmp_path):
    s=Store(tmp_path);cases=populate(s,1);u=UnifiedRuntime(s);a=next(iter(cases))
    row,snap,res,v=cases[a]
    u.run(10,24,1,adapter(cases),at=AT,models={})
    old=u.members(10)[0]
    assert old["version"]==v and load(old["results"],{}).get("tns")
    changed=copy.deepcopy(snap)
    changed["rows"][0]["r:psfFlux"]+=100
    assert review.version(row,changed)!=v
    u.open(11,24,1,AT+1800)
    rid=u.reserve(11,a,"sync",AT+1800,expected_version=v)
    assert u.finish(rid,{"state":"complete","snapshot":changed},AT+1800)
    updated=u.members(11)[0]
    assert updated["version"]!=v
    assert list(load(updated["results"],{}))==["sync"]
    assert not load(updated["claim"],{})["report_allowed"]
    with pytest.raises(ValueError):u.reserve(11,a,"tns",AT+1801,expected_version=v)
    rid=u.reserve(11,a,"tns",AT+1801,expected_version=updated["version"])
    with s.db:
        row2=dict(row,status="changed")
        s.db.execute("UPDATE targets SET row_json=? WHERE alias=?",(json.dumps(row2),a))
    assert not u.finish(rid,res["tns"],AT+1802)
    assert s.db.execute("SELECT state FROM unified_requests WHERE id=?",(rid,)).fetchone()[0]=="stale"
    s.close()

def test_rotation_and_failed_sync(tmp_path):
    s=Store(tmp_path);cases=populate(s,7);u=UnifiedRuntime(s);selected=set()
    for c in range(4):
        result=u.run(c,6,2,lambda *args:{"state":"rate_limited"},at=AT+c*1800,models={})
        assert all(x["task"]=="sync" for x in result["trace"])
        selected.update(x["alias"] for x in result["trace"])
        assert result["remaining"]==4
    assert len(selected)==7
    h,t=u.health()
    assert h.probability(("rubin","sync"),t)<.85
    s.close()

def test_actual_bot_tick_shadow_isolation(tmp_path):
    import csv
    from astroscout.bot_runtime import tick
    state=tmp_path/"state";archive=tmp_path/"archive";archive.mkdir()
    s=Store(state);cases=populate(s,2)
    rows=[x[0] for x in cases.values()]
    with (archive/"targets.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for row in rows:
        folder=archive/row["folder"];folder.mkdir()
        (folder/"target.json").write_text(json.dumps(row),encoding="utf-8")
    before={p.relative_to(archive):p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    out=tick(s,archive,live=True,adapter=adapter(cases),limit=2,unified_budget=12)
    assert out["members"]==2 and out["remaining"]>=0 and not out["report_allowed"]
    assert any(v["task"]!="sync" for v in out["trace"])
    assert s.db.execute("SELECT count(*) FROM outbox").fetchone()[0]==0
    assert before=={p.relative_to(archive):p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):tick(s,archive,live=True,discover=True,unified_budget=12)
    s.close()

def test_training_cutoff_excludes_active_targets_and_freezes_model(tmp_path):
    from astroscout.scientific_acquisition import extract_scenario,SCENARIO_SCHEMA
    s=Store(tmp_path);cases=populate(s,66);u=UnifiedRuntime(s)
    with s.db:
        for alias,(row,snap,res,v) in cases.items():
            sc=extract_scenario(row,snap,res,v,datetime.fromtimestamp(AT,timezone.utc))
            s.db.execute("INSERT INTO scientific_cohorts VALUES (?,?,?,?,?,?,?)",
                (alias,v,SCENARIO_SCHEMA,json.dumps(sc),policy.digest(sc),policy.digest(res),AT-100))
    u.open(10,8,2,AT)
    model=u.models(u.members(10),AT)
    assert list(model)==["rubin"]
    r=u.run(10,8,2,adapter(cases),at=AT)
    assert r["trained_surveys"]==["rubin"]
    with s.db:
        s.db.execute("UPDATE scientific_cohorts SET time=? WHERE alias=?", (AT+1,"AS-066"))
    # Changing the historical eligible cohort invalidates the frozen model.
    with pytest.raises(ValueError,match="frozen cycle model changed"):
        u.run(10,8,2,adapter(cases),at=AT+1)
    s.close()
