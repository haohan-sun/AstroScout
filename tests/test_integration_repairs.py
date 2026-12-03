import json
import numpy as np
from astropy.time import Time
from datetime import datetime,timezone,timedelta
from astroscout import survey_engine as se
from astroscout.bot_runtime import Store


from unittest.mock import patch
from astroscout.bot_runtime import discovery
from astroscout.sungrazer import Frame,stack_observations
from astroscout.sungrazer_stack import StackConfig,shift_and_stack,StackBudgetError
def test_rubin_saturation_shrinks_oldest_window(tmp_path):
    calls=[]
    def rub(a,b,n):
        calls.append((a.timestamp(),b.timestamp(),n))
        return set(),[{"provider":"fink","state":"budget_limit" if len(calls)==1 else "ok"}]
    s=Store(tmp_path)
    try:
        with patch.object(se,"discover_ztf",return_value=(set(),[{"state":"ok"}])),patch.object(se,"discover_rubin",rub),patch("astroscout.bot_runtime.now",side_effect=lambda:1800000000):
            discovery(s)
        with patch.object(se,"discover_ztf",return_value=(set(),[{"state":"ok"}])),patch.object(se,"discover_rubin",rub),patch("astroscout.bot_runtime.now",return_value=1800018000):
            discovery(s)
        assert calls[1][0]==calls[0][0]
        assert calls[1][1]-calls[1][0]==10800
        assert s.scan_coverage("rubin")["covered_through"]==calls[1][1]
        assert s.scan_coverage("rubin")["oldest_pending"]==calls[1][1]
    finally:s.close()
def test_tag_stopdate_and_scope_validation():
    start=datetime(2026,11,28,tzinfo=timezone.utc);end=start+timedelta(hours=2)
    def query(*args,**kw):
        assert kw["payload"]["stopdate"]=="2026-11-28 02:00:00"
        return [{"r:diaObjectId":"171145617831100564","r:midpointMjdTai":Time(end+timedelta(hours=2)).tai.mjd}]
    ids,m=se.discover_rubin(start,end,100,tags=("most_likely_sn",),query=query)
    assert not ids and m[0]["state"]=="window_mismatch"
def test_budget_deferred_tasks_are_explicit():
    r={"survey":"rubin","oid":"171145617831100564","state":"candidate_review","position":{"ra_deg":1,"dec_deg":2},"official_tns":"not_checked","mirror_state":"no_match"}
    pair=(r["survey"],r["oid"])
    assert se.verification_tasks(r,1,1)=={"tns":"pending_budget","catalogs":"pending_budget"}
    assert se.coverage_receipt([], {pair},[pair],[r],1,1)["retry_targets"]==[{"survey":pair[0],"oid":pair[1]}]
    assert se.verification_tasks(r,0,0)=={"tns":"disabled","catalogs":"disabled"}
    r["official_tns"]={"state":"no_match"};r["catalog_evidence"]={"gaia":[{"state":"no_match"}]}
    assert se.inspection_needs_retry(r,1,1)
    r["catalog_evidence"]={k:[{"state":"no_match"}] for k in se.REQUIRED_PUBLIC_CATALOGS}
    assert not se.inspection_needs_retry(r,1,1)
    r["catalog_evidence"]["vsx"][0]["truncated"]=True
    assert se.inspection_needs_retry(r,1,1)
def test_grid_resolution_and_exposure_evidence():
    rng=np.random.default_rng(42);times=np.linspace(0,1.8,10)
    yy,xx=np.mgrid[:80,:80];center=np.array([40.,40.]);vel=np.array([6.,-4.])
    cube=np.array([rng.normal(size=xx.shape)+10*np.exp(-((xx-x)**2+(yy-y)**2)/2) for x,y in center+(times-np.median(times))[:,None]*vel],dtype=np.float32)
    result=shift_and_stack(cube,times,StackConfig(max_speed=10,velocity_step=3,max_grid_drift_px=1.5,threshold=6.))
    assert result["interior_grid_max_displacement_px"]<=1.5+1e-9
    h=min(result["hypotheses"],key=lambda h:np.linalg.norm(np.asarray(h["reference_xy"])-center))
    assert len(h["frame_scores"])==10
    assert len(h["positive_frame_indices"])>=5
    header={"CRPIX1":40.,"CRPIX2":40.,"CDELT1":12.,"CDELT2":12.,"CROTA2":0.}
    frames=[Frame(str(i),"a"*64,float(t*3600),"c2",(),frame,header) for i,(t,frame) in enumerate(zip(times,cube))]
    obs=stack_observations(h,frames,frames[0],1,result["reference_hours"],times)
    assert len(obs)==10 and all(o["position_kind"]=="predicted_not_centroid" for o in obs)
    assert any(o["state"]=="local_native_contrast" and o["native_mean_contrast_mad"]>0 for o in obs)
    json.dumps(obs,allow_nan=False)

def test_saturated_minimum_rubin_window_does_not_hide_new_discovery(tmp_path):
    s=Store(tmp_path)
    try:
        now=1800000000
        c=s.scan_coverage("rubin")
        c.update(oldest_pending=now-7200,rubin_scan_span_seconds=60,rubin_request_limit=1000)
        with s.db:s.setmeta("scan_coverage:rubin",c)
        calls=[]
        def rub(a,b,n):
            calls.append((a.timestamp(),b.timestamp(),n))
            return ({"171145617831100564"},[{"state":"budget_limit"}]) if n==1000 else ({"171145617831100565"},[{"state":"ok"}])
        with patch.object(se,"discover_ztf",return_value=(set(),[{"state":"ok"}])),patch.object(se,"discover_rubin",rub),patch("astroscout.bot_runtime.now",return_value=now):
            discovery(s)
        c=s.scan_coverage("rubin")
        assert c["oldest_pending"]==now-7200 and c["covered_through"] is None
        assert c["saturation_at_minimum_span"] and not c["latest_live_probe"]["advances_contiguous_coverage"]
        assert len(calls)==2 and calls[1][1]==now
        assert s.db.execute("SELECT count(*) FROM inbox WHERE survey='rubin'").fetchone()[0]==2
    finally:s.close()

def test_scan_output_keeps_deferred_verification_in_followup_file(tmp_path):
    ids=["171145617831100564","171145617831100565"]
    seeds=tmp_path/"seeds.json"
    seeds.write_text(json.dumps([{"survey":"rubin","oid":i} for i in ids]))
    out=tmp_path/"out"
    def inspect(survey,oid,*a,**kw):
        return {"survey":survey,"oid":oid,"state":"candidate_review","position":{"ra_deg":1,"dec_deg":2},"official_tns":"not_checked","mirror_state":"no_match","review":{"review_priority":1}}
    cats={k:[{"state":"no_match"}] for k in se.REQUIRED_PUBLIC_CATALOGS}
    with patch.object(se,"inspect",side_effect=inspect),patch.object(se,"tns_lookup",return_value={"state":"no_match"}),patch.object(se,"catalogs",return_value=cats):
        assert se.main(["--followup-only","--seeds",str(seeds),"--output",str(out),"--tns-limit","1","--catalog-limit","1"])==2
    manifest=json.loads((out/"manifest.json").read_text())
    assert manifest["coverage_incomplete"]
    pending=json.loads((out/"followup-seeds.json").read_text())
    assert pending==[{"survey":"rubin","oid":ids[1]}]
    item=json.loads((out/"targets"/"rubin"/ids[1]/"inspection.json").read_text())
    assert item["verification_tasks"]=={"tns":"pending_budget","catalogs":"pending_budget"}


def test_followup_seeds_rotate_rate_limited_checks_across_runs(tmp_path):
    ids=["171145617831100564","171145617831100565"]
    seeds=tmp_path/"seeds.json"
    seeds.write_text(json.dumps([{"survey":"rubin","oid":oid} for oid in ids]))
    def inspect(survey,oid,*args,**kwargs):
        return {"survey":survey,"oid":oid,"state":"candidate_review",
                "position":{"ra_deg":10+ids.index(oid),"dec_deg":2},
                "mirror_state":"no_match","review":{"review_priority":3-ids.index(oid)}}

    with patch.object(se,"inspect",side_effect=inspect), \
            patch.object(se,"tns_lookup",return_value={"state":"rate_limited"}) as tns, \
            patch.object(se,"catalogs",return_value={}) as catalogs:
        for cycle in range(3):
            out=tmp_path/f"cycle-{cycle}"
            assert se.main(["--followup-only","--seeds",str(seeds),"--output",str(out),
                            "--tns-limit","1","--catalog-limit",str(int(cycle>0))])==2
            seeds=out/"followup-seeds.json"
    assert [call.args[0] for call in tns.call_args_list]==[10,11,10]
    assert [call.args[0] for call in catalogs.call_args_list]==[10,11]
    queue={row["oid"]:row["verification_attempts"] for row in json.loads(seeds.read_text())}
    assert queue=={ids[0]:{"tns":2,"catalogs":1},ids[1]:{"tns":1,"catalogs":1}}
