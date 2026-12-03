import tempfile
import unittest
import json
from threading import Event
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from astropy.time import Time
from astroscout import survey_engine as e

OID="123456789012345678"
ZID="ZTF26aaaaaaa"
NOW=datetime(2026,11,29,tzinfo=timezone.utc)
START=NOW-timedelta(days=2)

def rubin(sid, night, **kw):
    return {"r:diaObjectId":OID,"r:diaSourceId":sid,"r:visit":night*100000+1,
            "r:midpointMjdTai":61370+night,"r:band":"g","r:psfFlux":1000.,
            "r:psfFluxErr":50.,"r:snr":20.,"r:reliability":.99,
            "r:ra":8.,"r:dec":-43.,**kw}

def ztf(sid,mjd,**kw):
    return {"oid":ZID,"candid":sid,"mjd":mjd,"fid":1,"isdiffpos":1,
            "rb":.98,"drb":.99,"sigmapsf":.05,"magpsf":19.,
            "sigmapsf_corr":.05,"magpsf_corr":19.,"ra":8.,"dec":-43.,**kw}

class SurveyTest(unittest.TestCase):
    def test_exact_ids(self):
        self.assertEqual(e.identifier(int(OID),"rubin"),OID)
        with self.assertRaises(ValueError):e.identifier(float(OID),"rubin")
        with self.assertRaises(ValueError):e.unique_rows([rubin(1.0,1)],"rubin",OID)
        self.assertEqual(len(e.unique_rows([rubin(123456789012345678,1),
                                           rubin(123456789012345679,1)],"rubin",OID)),2)
    def test_ztf_class_independent_pages(self):
        calls=[]
        def query(method,url,params):
            calls.append(params)
            return {"items":[{"oid":ZID,"lastmjd":Time(NOW).mjd}]} if params["page"]==1 else {"items":[]}
        ids,m=e.discover_ztf(START,NOW,1,2,query)
        self.assertEqual(ids,{ZID})
        self.assertEqual(len(calls),2)
        self.assertNotIn("classifier",calls[0])
        self.assertNotIn("class",calls[0])
        self.assertEqual(m[-1]["state"],"ok")
    def test_budget_limit(self):
        def query(*a,**kw):
            return {"items":[{"oid":ZID,"lastmjd":Time(NOW).mjd}]}
        _,m=e.discover_ztf(START,NOW,1,1,query)
        self.assertEqual(m[0]["state"],"budget_limit")
    def test_repeated_page(self):
        def query(*a,**kw):
            return {"items":[{"oid":ZID,"lastmjd":Time(NOW).mjd}]}
        _,m=e.discover_ztf(START,NOW,1,3,query)
        self.assertEqual(m[-1]["state"],"repeated_page")

    def test_nonconsecutive_pagination_cycle_is_visible(self):
        alternate="ZTF26aaaaaab"
        def query(method,url,params):
            oid=[ZID,alternate,ZID][params["page"]-1]
            return {"items":[{"oid":oid,"lastmjd":Time(NOW).mjd}]}
        ids,manifest=e.discover_ztf(START,NOW,1,5,query)
        self.assertEqual(ids,{ZID,alternate})
        self.assertEqual(manifest[-1]["state"],"repeated_page")
        self.assertEqual(manifest[-1]["repeats_page"],1)

    def test_provider_scope_mismatch_preserves_in_window_objects(self):
        def query(*args,**kwargs):
            return {"items":[{"oid":ZID,"lastmjd":Time(NOW).mjd},
                             {"oid":"ZTF26aaaaaab","lastmjd":Time(NOW).mjd+1}]}
        ids,manifest=e.discover_ztf(START,NOW,10,2,query)
        self.assertEqual(ids,{ZID})
        self.assertEqual(manifest[0]["state"],"window_mismatch")
        self.assertEqual(manifest[0]["outside_window_rows"],1)

    def test_readonly_manifest_records_public_backlog_and_progress(self):
        requests=[{"provider":"fink","tag":"example","state":"budget_limit"}]
        inspection={"survey":"rubin","oid":OID,"state":"empty_response"}
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            with patch.object(e,"discover_rubin",return_value=({OID},requests)), \
                    patch.object(e,"discover_ztf",return_value=({ZID},[])), \
                    patch.object(e,"inspect",return_value=inspection):
                status=e.main(["--output",str(output),"--max-objects","1","--tns-limit","0","--catalog-limit","0"])
            manifest=json.loads((output/"manifest.json").read_text())
            self.assertEqual(status,2)
            self.assertEqual(manifest["coverage"]["channels"][0]["state"],"budget_limit")
            self.assertEqual(manifest["coverage"]["deferred_targets"],[{"survey":"ztf","oid":ZID}])
            self.assertEqual(manifest["coverage"]["inspection_states"],{"empty_response":1})
            self.assertEqual(manifest["coverage"]["tns"]["state"],"disabled")
            self.assertEqual(manifest["coverage"]["catalogs"]["state"],"disabled")
            target=output/"targets"/"rubin"/OID/"inspection.json"
            self.assertEqual(json.loads(target.read_text())["state"],"empty_response")
            retry=e.read_seed_file(output/"followup-seeds.json")
            self.assertEqual(retry,{("rubin",OID),("ztf",ZID)})

    def test_discovery_interruption_has_a_run_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            def interrupt(*args):
                manifest=json.loads((output/"manifest.json").read_text())
                self.assertEqual(manifest["phase"],"discovery")
                raise KeyboardInterrupt
            with patch.object(e,"discover_rubin",side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                e.main(["--output",str(output)])
            manifest=json.loads((output/"manifest.json").read_text())
            self.assertEqual(manifest["persistence_state"],"failed")
            self.assertEqual(manifest["error"],"KeyboardInterrupt")

    def test_saved_inspection_survives_a_later_worker_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/"out"
            seeds=Path(directory)/"seeds.json"
            seeds.write_text(json.dumps([{"survey":"rubin","oid":OID},{"survey":"ztf","oid":ZID}]))
            saved=Event()
            receipt=output/"targets"/"rubin"/OID/"inspection.json"
            original_dump=e.dump
            def persist(path,data):
                original_dump(path,data)
                if path==receipt:
                    saved.set()
            def inspect(survey,oid,cutoff,*,end_mjd):
                if survey=="rubin":
                    return {"survey":survey,"oid":oid,"state":"followup_required","rows":[rubin(1,1)]}
                self.assertTrue(saved.wait(5),"first receipt must be written before all results return")
                raise RuntimeError("fixture interrupted a later worker")
            with patch.object(e,"inspect",side_effect=inspect), patch.object(e,"dump",side_effect=persist):
                with self.assertRaises(RuntimeError):
                    e.main(["--followup-only","--seeds",str(seeds),"--output",str(output)])
            self.assertTrue(receipt.is_file())
            self.assertTrue(receipt.with_name("sources.json").is_file())
            manifest=json.loads((output/"manifest.json").read_text())
            self.assertEqual(manifest["persistence_state"],"failed")
            self.assertEqual(manifest["coverage"]["pending_inspections"],[{"survey":"ztf","oid":ZID}])
    def test_rubin_window(self):
        def query(*a,**kw):
            return [{"r:diaObjectId":OID,"r:midpointMjdTai":Time(NOW).tai.mjd}]
        ids,m=e.discover_rubin(START,NOW,1,("example",),query)
        self.assertEqual(ids,{OID})
        self.assertEqual(m[0]["state"],"budget_limit")
    def test_seed_without_broker_class(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"seeds.jsonl"
            p.write_text('{"r:diaObjectId":'+OID+'}\n{"survey":"ztf","oid":"'+ZID+'"}\n')
            self.assertEqual(e.read_seed_file(p),{("rubin",OID),("ztf",ZID)})
    def test_motion_and_single_night(self):
        cutoff=Time(START).mjd
        self.assertEqual(e.analyze("rubin",OID,[rubin(1,1)],{},cutoff)["state"],"followup_required")
        self.assertEqual(e.analyze("rubin",OID,[rubin(1,1),rubin(2,2,**{"r:ra":9.})],{},cutoff)["state"],"astrometry_review")
    def test_ztf_history(self):
        rows=[ztf(i,61300+i) for i in range(12)]
        rows.append(ztf(99,61370,magpsf_corr=16.))
        h=e.historical_baseline(rows,61360)
        self.assertEqual(h["g"]["n"],12)
        self.assertEqual(h["g"]["median"],19.)
        r=e.analyze("ztf",ZID,rows,{},61360)
        self.assertEqual(r["quality_nights"],13)
        self.assertTrue(r["review"]["strong_baseline_anomaly"])
    def test_ztf_sso_sentinel(self):
        a=ztf(1,61370,ssnamenr="-999")
        b=ztf(2,61371,ssnamenr="-99")
        self.assertTrue(e.ztf_quality(a))
        self.assertFalse(e.ztf_quality(ztf(3,61371,ssnamenr="12345")))
        self.assertEqual(e.analyze("ztf",ZID,[a,b],{},61360)["review"]["quality_detections"],2)
    def test_recent_event_nights_not_historical_nights(self):
        rows=[ztf(i,61300+i) for i in range(12)]+[ztf(99,61370)]
        r=e.analyze("ztf",ZID,rows,{},61360)
        self.assertEqual(r["event_nights"],1)
        self.assertEqual(r["state"],"followup_required")

    def test_rubin_independent_recent_nights_use_tai_cutoff(self):
        cutoff=Time(START)
        at_cutoff=cutoff.tai.mjd
        rows=[rubin(1,1),rubin(2,2),rubin(3,3)]
        for r,epoch in zip(rows,[at_cutoff-2,at_cutoff-0.0001,at_cutoff]):
            r["r:midpointMjdTai"]=epoch
        result=e.analyze("rubin",OID,rows,{},cutoff.mjd)
        self.assertEqual(result["quality_nights"],3)
        self.assertEqual(result["event_nights"],1)
        self.assertEqual(result["state"],"followup_required")

    def test_post_window_exposure_stays_in_raw_receipt_but_not_event(self):
        start,end=Time(START),Time(NOW)
        rows=[rubin(1,1),rubin(2,2)]
        rows[0]["r:midpointMjdTai"]=end.tai.mjd
        rows[1]["r:midpointMjdTai"]=end.tai.mjd+0.01
        result=e.analyze("rubin",OID,rows,{},start.mjd,end_mjd=end.mjd)
        self.assertEqual(len(result["rows"]),2)
        self.assertEqual(result["event_nights"],1)
        self.assertEqual(result["state"],"followup_required")

    def test_failed_optional_verification_stays_in_retry_queue(self):
        record={"survey":"rubin","oid":OID,"state":"candidate_review",
                "official_tns":{"state":"rate_limited"},
                "catalog_evidence":{"gaia":[{"state":"unavailable"}]}}
        receipt=e.coverage_receipt([], {("rubin",OID)}, [("rubin",OID)], [record], 1, 1)
        self.assertEqual(receipt["retry_targets"],[{"survey":"rubin","oid":OID}])
        self.assertEqual(receipt["tns"]["results"],{"rate_limited":1})
    def test_failed_provider_not_negative(self):
        def fail(*a,**kw):raise ValueError("bad response")
        self.assertEqual(e.inspect("rubin",OID,61370,fail)["state"],"unavailable")
        self.assertEqual(e.mirror_context("rubin",OID,fail)["state"],"unavailable")
    def test_known_report(self):
        def query(method,url,**kw):
            if url==e.MIRROR:
                return {"results":[{"key":"lsst:"+OID,"object":{"tns_name":"AT example"}}]}
            return [rubin(1,1),rubin(2,2)]
        self.assertEqual(e.inspect("rubin",OID,61370,query)["state"],"known_report")
    def test_empty_response(self):
        self.assertEqual(e.inspect("rubin",OID,61370,lambda *a,**kw:[])["state"],"empty_response")

if __name__=="__main__":unittest.main()
