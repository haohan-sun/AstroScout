import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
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
