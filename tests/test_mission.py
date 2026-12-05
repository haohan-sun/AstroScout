import json
from datetime import datetime,timezone
from pathlib import Path
import pytest
from astroscout.mission import allocate
from astroscout.agent_api import AgentAPI
from astroscout import integrated_runtime as runtime
from scripts.benchmark_evidence_revision import fixture

def test_bounded_allocation():
    for total in range(5,129):
        for a,b in [(0,0),(10000,0),(0,10000),(30,10)]:
            r=allocate(total,a,b)
            assert sum(r.values())==total and 3<=r["alerts"]<=64 and r["images"]>=2
    assert allocate(36,64,0)["alerts"]>allocate(36,0,64)["alerts"]
    assert allocate(100,1,0,True,False)=={"alerts":64,"images":0,"unused":36}
    assert allocate(36,0,1,False,True)["images"]==36
    with pytest.raises(ValueError):allocate(4,0,0)

def test_joint_api_frozen_and_shared_queue(tmp_path,monkeypatch):
    now=datetime(2026,12,3,tzinfo=timezone.utc)
    row,snap,results,v=fixture(103,now);oid=row["object_id"]
    monkeypatch.setattr(runtime.se,"discover_rubin",lambda *a,**kw:({oid},[{"state":"ok","provider":"fink","rows":1}]))
    monkeypatch.setattr(runtime.se,"discover_ztf",lambda *a,**kw:(set(),[{"state":"unavailable"}]))
    from astroscout import image_acquisition,offline_batch
    calls=[]
    def acquire(root,day):
        calls.append("acquire")
        root.mkdir(parents=True,exist_ok=True)
        return {"state":"acquired","frames_root":str(root),"cameras":{"c3":{"state":"acquired","frames":5}}}
    def batch(root,out,**kw):
        calls.append("batch")
        out.mkdir(parents=True,exist_ok=True)
        (out/"fixture.json").write_text(json.dumps({"result":{"groups":[{"tracks":[{"observations":[],"state":"unverified_tracklet"}]}]}}))
        return {"cameras":{"c3":{"state":"screened","file":"fixture.json"}}}
    monkeypatch.setattr(image_acquisition,"acquire_corona",acquire)
    monkeypatch.setattr(offline_batch,"run",batch)
    original=runtime.cycle_run
    def adapter(task,row,snapshot):
        calls.append(task)
        return {"state":"complete","snapshot":snap} if task=="sync" else results[task]
    monkeypatch.setattr(runtime,"cycle_run",lambda root,**kw:original(root,at=now.timestamp(),adapter=adapter,**kw))
    api=AgentAPI(tmp_path/"api")
    args={"cycle":1,"mission_budget":24,"targets":1,"local_targets":1}
    a=api.call("run_mission",args)["result"]
    assert a["queue_counts"]=={"rubin":1,"c3":1},a
    assert a["mission_accounting"]["complete"] and a["mission_accounting"]["total_spent"]<=24
    assert a["camera_coverage"]["c3"]["frames"]==5
    n=len(calls)
    assert api.call("run_mission",args)["result"]==a and len(calls)==n
    assert api.call("get_cycle",{"cycle":1})["result"]==a
    assert api.call("list_candidates",{})["result"]["total"]==1
    l=api.call("list_coronagraph",{"workspace":"discovery"})["result"]
    assert l["total"]==1
    assert api.call("get_coronagraph_review",{"workspace":"discovery","candidate_id":l["items"][0]["candidate_id"]})["result"]["review_tasks"]
    with pytest.raises(ValueError):api.call("run_mission",dict(args,mission_budget=25))
