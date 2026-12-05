import json
from datetime import datetime,timezone
from pathlib import Path
import pytest
from astroscout.integrated_runtime import cycle_run
from astroscout.xmo_discovery import associate
from scripts.benchmark_evidence_revision import fixture

def test_discovery_dispatch_restart(tmp_path):
    at=datetime(2026,12,3,tzinfo=timezone.utc)
    row,snap,results,version=fixture(100,at)
    oid=row["object_id"]
    seed=tmp_path/"public.json"
    seed.write_text(json.dumps([{"survey":"rubin","oid":oid}]))
    calls=[]
    def adapter(task,row,snapshot):
        calls.append(task)
        return {"state":"complete","snapshot":snap} if task=="sync" else results[task]
    kw=dict(at=at.timestamp(),seed_files=[seed],public=False,adapter=adapter,budget=24,targets=1)
    a=cycle_run(tmp_path/"state",1,**kw)
    assert a["queue_counts"]=={"rubin":1}
    assert a["outbox_count"]==0 and not a["report_allowed"]
    assert "sync" in calls and len(calls)>1,a
    assert a["stages"]["scientific_dispatch"]["remaining"]>=0
    assert a["stages"]["scientific_learning"]["state"]=="recorded"
    n=len(calls)
    b=cycle_run(tmp_path/"state",1,**kw)
    assert len(calls)==n and b["queue_counts"]==a["queue_counts"]
    c=cycle_run(tmp_path/"state",2,**kw)
    assert c["queue_counts"]==a["queue_counts"]
    assert c["outbox_count"]==0

def test_existing_state_refused(tmp_path):
    (tmp_path/"other").write_text("production")
    with pytest.raises(ValueError):cycle_run(tmp_path,1,public=False)

def test_xmo_identity_and_epoch():
    def d(ra,sha,mjd,verified=True,method="zogy"):
        return {"ra":ra,"dec":0.,"x":1.,"y":1.,"score":8.,"science_sha256":sha,
                "reference_sha256":"ref","mjd":mjd,"epoch_verified":verified,"methods":[method]}
    rows=[d(359.9999,"a",60000.),d(.0001,"a",60000.,method="learned"),
          d(.0002,"b",60001.),d(.0002,"c",60002.,False),d(.1,"d",60001.)]
    r=associate(rows)
    assert len(r)==2
    g=next(x for x in r if len(x["detections"])==3)
    assert g["verified_nights"]==2
    assert g["coordinate_egress"] is False and not g["report_allowed"]
    assert set(next(x for x in g["detections"] if x["science_sha256"]=="a")["methods"])=={"learned","zogy"}

def test_real_provider_adapter_error_not_false_negative(tmp_path):
    def query(*a,**kw):raise RuntimeError("offline")
    r=cycle_run(tmp_path/"state",1,query=query,public=True,adapter=lambda *a:{"state":"unavailable"},targets=1)
    s=r["stages"]["public_discovery"]
    assert s["state"]=="screened"
    assert all(any(x["state"]=="unavailable" for x in g["receipts"]) for g in s["groups"].values())
    assert r["queue_counts"]=={} and r["outbox_count"]==0
