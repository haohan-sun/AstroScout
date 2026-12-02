import copy
import json
import tempfile
import unittest
from collections import Counter
from datetime import datetime,timezone,timedelta
from pathlib import Path
from astroscout.epoch_cache import EpochCache,TTL_SECONDS
from astroscout.review_agent import review_one
from astroscout.bot_runtime import Store
from scripts.benchmark_evidence_revision import fixture
from test_bot_runtime import fixture as archive_fixture
from test_candidate_review import ROW

class IncrementalTests(unittest.TestCase):
    def test_exact_epoch_cache_restore_and_expiry(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);clock=[datetime.now(timezone.utc)];calls=[]
            def provider(ra,dec,jd,obs,radius):
                calls.append((ra,dec,jd,obs,radius))
                return {"state":"no_match","results":[],"epoch_jd":jd,"observer":obs,
                    "radius_arcsec":radius,"checked_utc":clock[0].isoformat(),"sha256":"a"*64}
            c=EpochCache(root,provider,lambda:clock[0])
            a=c.query(20.,30.,2461370.5,"X05")
            clock[0]+=timedelta(minutes=10)
            c=EpochCache(root,provider,lambda:clock[0])
            b=c.query(20.,30.,2461370.5,"X05")
            self.assertTrue(b["cache_reused"])
            self.assertEqual(a["checked_utc"],b["checked_utc"])
            c.query(20.000001,30.,2461370.5,"X05")
            c.query(20.,30.,2461370.5,"I41")
            c.query(20.,30.,2461370.5,"X05",radius=10)
            self.assertEqual(len(calls),4)
            clock[0]+=timedelta(seconds=TTL_SECONDS+1)
            self.assertFalse(c.query(20.,30.,2461370.5,"X05")["cache_reused"])
            self.assertEqual(len(calls),5)
    def test_failure_and_corrupt_cache_not_negative(self):
        with tempfile.TemporaryDirectory() as d:
            now=datetime.now(timezone.utc);root=Path(d);calls=[]
            def provider(*q):
                calls.append(q)
                return {"state":"unavailable"} if len(calls)<3 else {"state":"no_match",
                    "results":[],"observer":q[3],"radius_arcsec":q[4],"epoch_jd":q[2],
                    "checked_utc":now.isoformat(),"sha256":"a"*64}
            c=EpochCache(root,provider,lambda:now)
            for _ in range(2):self.assertEqual(c.query(20.,30.,2461370.5,"X05")["state"],"unavailable")
            self.assertEqual(list(root.glob("*.json")),[])
            c.query(20.,30.,2461370.5,"X05")
            next(root.glob("*.json")).write_text("invalid")
            self.assertFalse(c.query(20.,30.,2461370.5,"X05")["cache_reused"])
            self.assertEqual(len(calls),4)
    def test_cached_epoch_expiry_cannot_be_reset_by_task_timestamp(self):
        from astroscout.scientific_assessment import assess
        now=datetime.now(timezone.utc)
        row,s,r,v=fixture(now=now)
        for x in r["minor_planet"]["response"]:
            x.update(cache_reused=True,checked_utc=(now-timedelta(seconds=TTL_SECONDS+1)).isoformat())
        a=assess(row,s,r,v,now=now)
        self.assertIn("minor_planet",a["evidence_graph"]["retry_tasks"])
        self.assertNotIn("minor_planet",a["checks"])
    def test_broker_duplicate_and_nonfinite_cannot_clear(self):
        from astroscout.extra_sources import lasair_rubin
        from types import SimpleNamespace
        row,s,r,v=fixture()
        expected=s["rows"]
        remote=[{"diaSourceId":x["r:diaSourceId"],**{k:x["r:"+k] for k in ("psfFlux","psfFluxErr","midpointMjdTai")}} for x in expected]
        class Session:
            def post(self,*args,**kwargs):
                return SimpleNamespace(status_code=200,content=b"fixture",raise_for_status=lambda:None,
                     json=lambda:{"objectId":row["object_id"],"candidates":remote})
        self.assertEqual(lasair_rubin(row["object_id"],expected,Session(),"fixture")["state"],"complete")
        remote.append(dict(remote[0],psfFlux=remote[0]["psfFlux"]*2))
        a=lasair_rubin(row["object_id"],expected,Session(),"fixture")
        self.assertEqual(a["state"],"incomplete")
        self.assertTrue(any(x["field"]=="duplicate_source" for x in a["conflicts"]))
        remote.pop();remote[0]["psfFlux"]=float("nan")
        a=lasair_rubin(row["object_id"],expected,Session(),"fixture")
        self.assertEqual(a["state"],"incomplete")
        self.assertTrue(any(x.get("reason")=="nonfinite_or_boolean" for x in a["conflicts"]))
    def test_pending_prevents_s_and_no_permission_retry(self):
        now=datetime.now(timezone.utc)
        row,s,r,v=fixture(now=now)
        with tempfile.TemporaryDirectory() as d:
            calls=Counter()
            r["image"]["state"]="incomplete"
            def adapter(task,*args):
                calls[task]+=1
                if task=="sync":return {"state":"complete","snapshot":s}
                return copy.deepcopy(r[task])
            x=review_one(row,Path(d),adapter,rounds=2)
            self.assertFalse(x["decision"]["report_allowed"])
            self.assertNotEqual(x["decision"]["grade"],"S")
            self.assertIn("image",x["pending"])
            r["broker_crosscheck"]={"state":"not_configured"}
            calls.clear()
            x=review_one(row,Path(d),adapter,rounds=3)
            self.assertEqual(calls["broker_crosscheck"],1)
            self.assertIn("broker_crosscheck",x["pending"])
    def test_stale_and_inprogress_grade(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive_fixture(root/"archive")
            store=Store(root/"state")
            try:
                store.import_archive(root/"archive")
                alias=ROW["AS_alias"]
                old={"decision":{"grade":"S","report_allowed":True},"pending":[],
                     "results":{"tns":{"checked_utc":(datetime.now(timezone.utc)-timedelta(minutes=11)).isoformat()}}}
                with store.db:
                    store.db.execute("UPDATE targets SET grade='S',latest_json=? WHERE alias=?",(json.dumps(old),alias))
                x=store.summary()["targets"][0]
                self.assertEqual(x["last_completed_grade"],"S")
                self.assertEqual(x["grade"],"A")
                self.assertFalse(x["decision"]["report_allowed"])
                store.checkpoint(alias,{}, {})
                self.assertEqual(store.summary()["targets"][0]["grade"],"reviewing")
            finally:store.close()

if __name__=="__main__":unittest.main()
