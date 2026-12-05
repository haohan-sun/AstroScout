import json,hashlib
from datetime import datetime,timezone
import numpy as np
import pytest
from astroscout.integrated_runtime import setup,put,cycle_run
from astroscout.bot_runtime import Store
from astroscout.local_review import run,setup as local_setup,source,review,native_frames
from astroscout.agent_api import AgentAPI
from astroscout import local_review as lr

def h(i):return hashlib.sha256(str(i).encode()).hexdigest()
def track(n=6,predicted=False):
    obs=[]
    for i in range(n):
        o={"sha256":h(i),"frame":str(i)+".fits","utc":datetime.fromtimestamp(1700000000+600*i,timezone.utc).isoformat(),
            "x_fits_1based":21.,"y_fits_1based":21.,"solar_x_arcsec":3000.+i*10,"solar_y_arcsec":2000.+i*5,"peak_mad_score":5.}
        if predicted:o["position_kind"]="predicted_not_centroid"
        obs.append(o)
    return {"observations":obs,"state":"unverified_tracklet"}
def test_local_review_persistent_fair_and_versioned(tmp_path):
    s=Store(tmp_path);setup(s)
    a,b=track(),track(predicted=True)
    put(s,"corona:"+h(100),"c2",a,"trajectory_review",1.)
    put(s,"corona:"+h(101),"c3",b,"aggregate_trajectory_review",2.)
    r=run(s.db,1,2,1);assert r["spent"]==2 and r["remaining"]==0
    assert run(s.db,1,2,1)==r
    with pytest.raises(ValueError):run(s.db,1,5,1)
    r=run(s.db,2,2,1);assert r["spent"]==2
    v=review(s.db,"corona:"+h(101),b)
    assert any(t["state"]=="insufficient_measured_support" for t in v["tasks"])
    r=run(s.db,3,3,1);assert r["spent"]==3
    assert any(t["state"]=="unavailable" for t in review(s.db,"corona:"+h(100),a)["tasks"])
    a["state"]="shared_motion_unresolved"
    put(s,"corona:"+h(100),"c2",a,"trajectory_review",3.)
    assert not review(s.db,"corona:"+h(100),a)["tasks"]
    s.close()
def test_xmo_local_no_egress(tmp_path):
    s=Store(tmp_path);setup(s)
    p={"detections":[{"science_sha256":h(i),"reference_sha256":h(12),"ra":10.,"dec":20.,"mjd":60000.+i,"score":6.,"methods":["zogy"],
        "epoch_verified":True,"registration_verified":True,"filter_verified":True} for i in range(2)]}
    put(s,"xmo:1","xmo",p,"queued",1.)
    r=run(s.db,1,2,1)
    assert r["spent"]==2 and not r["coordinate_egress"]
    rr=review(s.db,"xmo:1",p)
    assert any(t["state"]=="multi_night_evidence" for t in rr["tasks"])
    assert all(not t["receipt"]["coordinate_egress"] for t in rr["tasks"])
    s.close()
def test_native_measured_and_digest(tmp_path,monkeypatch):
    from types import SimpleNamespace
    folder=tmp_path/"c2";folder.mkdir()
    p=track()
    rng=np.random.default_rng(2)
    data=rng.normal(1,.2,(64,64));data[19:22,19:22]+=4
    for i in range(6):(folder/(str(i)+".fits")).write_bytes(b"fixture")
    def load(path,camera):
        i=int(path.stem)
        return SimpleNamespace(digest=h(i),t=1700000000+600*i,data=data,world=lambda x,y:(3000.+i*10,2000.+i*5))
    monkeypatch.setattr(lr.sungrazer,"load",load);monkeypatch.setattr(lr.sungrazer,"lasco_c3_bleed_mask",lambda f:None)
    r=native_frames(p,"c2",tmp_path,{})
    assert r["remeasured"]==6 and r["positive_contrast"]==6
    p["observations"][0]["sha256"]=h(99)
    assert native_frames(p,"c2",tmp_path,{})["remeasured"]==5
    assert native_frames(track(predicted=True),"c2",tmp_path,{})["state"]=="insufficient_measured_support"
def test_corona_api_isolation_and_validation(tmp_path):
    a=AgentAPI(tmp_path/"api")
    assert a.call("list_coronagraph",{})["result"]["total"]==0
    with pytest.raises(ValueError):a.call("get_coronagraph_review",{"candidate_id":"xmo:private"})
    a.corona.mkdir();s=Store(a.corona);setup(s)
    p=track();key="corona:"+h(100)
    put(s,key,"c2",p,"trajectory_review",1.)
    put(s,"xmo:private","xmo",{"ra":12.},"queued",1.)
    run(s.db,1,2,1);s.close()
    d=a.call("list_coronagraph",{})["result"]
    assert d["total"]==1 and d["items"][0]["candidate_id"]==key
    v=a.call("get_coronagraph_review",{"candidate_id":key})["result"]
    assert len(v["observations"])==6 and len(v["review"]["tasks"])==2 and not v["report_allowed"]


def test_retry_is_bounded_and_preserves_attempts(tmp_path):
    s=Store(tmp_path);setup(s);p=track();key="corona:"+h(100)
    put(s,key,"c2",p,"trajectory_review",1.)
    assert run(s.db,1,5,1)["spent"]==5
    assert run(s.db,2,5,1)["spent"]==3
    assert run(s.db,2,5,1)["spent"]==3
    assert run(s.db,3,5,1)["spent"]==3
    assert run(s.db,4,5,1)["spent"]==0
    assert s.db.execute("SELECT count(*) FROM local_review_attempts WHERE task='native_frames'").fetchone()[0]==3
    s.close()

def test_corona_followup_cycle_no_network(tmp_path):
    a=AgentAPI(tmp_path/"api")
    args={"cycle":1,"fetch":False,"local_budget":4}
    r=a.call("discover_coronagraph",args)["result"]
    assert r["http_attempts"]==0 and r["outbox_count"]==0
    assert a.call("get_cycle",{"cycle":1,"workspace":"coronagraph"})["result"]==r
    assert a.call("discover_coronagraph",args)["result"]==r
