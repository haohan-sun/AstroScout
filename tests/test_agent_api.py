import json
import pytest
from astroscout.agent_api import AgentAPI,tool_specs,validate
from astroscout import integrated_runtime as runtime
from scripts.benchmark_evidence_revision import fixture
from datetime import datetime,timezone

def test_tool_contract_and_state(tmp_path):
    a=AgentAPI(tmp_path/"api")
    assert len(tool_specs())==10 and a.call("list_candidates",{})["result"]["items"]==[]
    for name,args in [("inspect",{"cycle":1,"survey":"rubin","oid":1}),("discover",{"cycle":True}),("discover",{"cycle":1,"report":True}),("discover",{"cycle":1,"budget":100}),("discover",{"cycle":1,"http_limit":5}),("inspect",{"cycle":1,"survey":"ztf","oid":"../../secret"})]:
        with pytest.raises(ValueError):a.call(name,args)
    bad=tmp_path/"existing";bad.mkdir();(bad/"state.sqlite3").touch()
    with pytest.raises(ValueError):AgentAPI(bad)

def test_public_inspection_real_dispatch_contract(tmp_path,monkeypatch):
    now=datetime(2026,12,3,tzinfo=timezone.utc)
    row,snap,results,v=fixture(101,now)
    original=runtime.cycle_run
    calls=[]
    def adapter(task,row,snapshot):
        calls.append(task)
        return {"state":"complete","snapshot":snap} if task=="sync" else results[task]
    def replay(root,**kw):return original(root,at=now.timestamp(),adapter=adapter,**kw)
    monkeypatch.setattr(runtime,"cycle_run",replay)
    a=AgentAPI(tmp_path/"api")
    args={"cycle":1,"survey":"rubin","oid":row["object_id"],"budget":24}
    r=a.call("inspect",args)
    assert r["report_allowed"] is False
    assert r["result"]["investigation"]["oid"]==row["object_id"]
    assert r["result"]["investigation"]["state"]=="investigated",r
    assert r["result"]["outbox_count"]==0 and calls
    n=len(calls)
    a.call("inspect",args)
    assert len(calls)==n
    assert a.call("get_investigation",{"survey":"rubin","oid":row["object_id"]})["result"]["tasks"]
    assert a.call("list_candidates",{})["result"]["total"]==0

def test_schema_copy():
    s=tool_specs();s[0]["function"]["parameters"]["properties"].clear()
    assert validate("discover",{"cycle":1})["budget"]==24


def test_discovery_receipt_and_pagination(tmp_path,monkeypatch):
    now=datetime(2026,12,3,tzinfo=timezone.utc)
    row,snap,results,v=fixture(103,now)
    oid=row["object_id"]
    monkeypatch.setattr(runtime.se,"discover_rubin",lambda *a,**kw:({oid},[{"state":"ok","provider":"fink","rows":1}]))
    monkeypatch.setattr(runtime.se,"discover_ztf",lambda *a,**kw:(set(),[{"state":"unavailable"}]))
    original=runtime.cycle_run
    def adapter(task,row,snapshot):
        return {"state":"complete","snapshot":snap} if task=="sync" else results[task]
    monkeypatch.setattr(runtime,"cycle_run",lambda root,**kw:original(root,at=now.timestamp(),adapter=adapter,**kw))
    a=AgentAPI(tmp_path/"api")
    d=a.call("discover",{"cycle":1,"extra_brokers":False,"targets":1,"budget":24})["result"]
    assert d["queue_counts"]=={"rubin":1} and d["coverage"]["ztf"]["receipts"][0]["state"]=="unavailable"
    assert a.call("get_cycle",{"cycle":1})["result"]==d
    l=a.call("list_candidates",{"survey":"rubin","limit":1})["result"]
    assert l["total"]==1 and l["items"][0]["oid"]==oid and l["items"][0]["providers"]==["fink_rubin"]
    assert a.call("get_investigation",{"survey":"rubin","oid":oid,"workspace":"discovery"})["result"]["state"]=="investigated"
