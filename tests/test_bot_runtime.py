import csv
import json
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from astroscout.bot_runtime import Store,exclusive,tick
from astroscout import candidate_review as policy
from astroscout import review_agent as review
from astroscout.tns_outbox import queue,send,poll,recover,parse_feedback
from astroscout.archive_sync import prepare,github_repo
from astroscout.scientific_assessment import tns_identity
from test_candidate_review import ROW,SNAP,ROWS

def fixture(root):
    (root/ROW["folder"]/"cloud-followup").mkdir(parents=True)
    (root/ROW["folder"]/"target.json").write_text(json.dumps(ROW),encoding="utf-8")
    (root/ROW["folder"]/"cloud-followup/latest.json").write_text(json.dumps(SNAP),encoding="utf-8")
    with (root/"targets.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(ROW))
        w.writeheader();w.writerow(ROW)

def payload():
    phot={"obsdate":"2026-12-01 00:00:00","flux":"19","flux_error":"0.1","flux_unit":"1","filterid":"2","instrumentid":"3"}
    return {"at_report":{"0":{"ra":{"value":"20","error":"0.3","units":"arcsec"},
        "dec":{"value":"30","error":"0.3","units":"arcsec"},
        "reporting_groupid":"1","data_source_groupid":"2","reporter":"Test Fixture",
        "discovery_datetime":"2026-12-01 00:00:00","at_type":"1","internal_name":"AS-001",
        "internal_ids":{"internal_name":"AS-001"},"photometry":{"photometry_group":{"0":phot}},
        "non_detection":{"obsdate":"2026-11-30 00:00:00","limiting_flux":"22","flux_unit":"1","filterid":"2","instrumentid":"3"}}}}

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.root=Path(self.t.name)
        self.archive=self.root/"archive"
        self.state=self.root/"state"
        fixture(self.archive)
        self.store=Store(self.state)
    def tearDown(self):
        self.store.close()
        self.t.cleanup()
    def enable_numbering(self):
        from unittest.mock import patch
        from astroscout.checkpoints import bind
        root=self.root/"durable"
        with patch("astroscout.checkpoints.canonical_archive"):
            return bind(self.store,root,self.archive,initialize=not (root/"CURRENT.json").exists(),expected_head="a"*40)
    def test_registry_restart_and_permanent_ids(self):
        self.store.import_archive(self.archive)
        self.enable_numbering()
        x=self.store.allocate("ztf","ZTF26abcdefg")
        self.assertEqual(x,"AS-002")
        self.store.close()
        self.store=Store(self.state)
        self.store.import_archive(self.archive)
        self.enable_numbering()
        self.assertEqual(self.store.allocate("ztf","ZTF26abcdefg"),x)
        self.assertEqual(self.store.allocate("ztf","ZTF26abcdefh"),"AS-003")
    def test_legacy_xmo_import(self):
        oid="XMO20261128J23062027P2243349";alias="AS-021"
        folder=self.archive/(alias+"_"+oid);folder.mkdir()
        (folder/"target.json").write_text(json.dumps({"AS_alias":alias,"object_id":oid,"folder":folder.name,"survey":"XMO"}))
        self.store.import_archive(self.archive)
        self.enable_numbering()
        self.assertEqual(len(self.store.summary()["targets"]),2)
        self.assertEqual(self.store.allocate("ztf","ZTF26abcdefg"),"AS-022")
    def test_atomic_conflict(self):
        self.store.import_archive(self.archive)
        self.enable_numbering()
        self.store.allocate("ztf","ZTF26abcdefg")
        self.store.db.execute("BEGIN IMMEDIATE")
        try:
            with self.assertRaises(ValueError):
                self.store._register(dict(ROW,AS_alias="AS-002",folder="AS-002_"+ROW["object_id"]),"archive",0)
        finally:
            self.store.db.rollback()
        self.assertEqual(len(self.store.summary()["targets"]),2)
    def test_restart_resume(self):
        calls=[]
        snap=dict(SNAP,fetched_utc=datetime.now(timezone.utc).isoformat())
        def adapter(task,row,prior):
            calls.append(task)
            if task=="sync":return {"state":"complete","snapshot":snap}
            if task=="tns":return {"state":"unavailable"}
            if task=="broker_crosscheck":
                ids=[str(x["r:diaSourceId"]) for x in prior["rows"]]
                return {"state":"complete","response":{"state":"complete","shared_source_ids":ids,
                    "compared_fields":3*len(ids),"conflicts":[],"response_sha256":"a"*64}}
            return {"state":"complete"}
        tick(self.store,self.archive,live=True,adapter=adapter,rounds=1)
        self.assertEqual(len(calls),len(review.TASKS))
        self.store.close();self.store=Store(self.state)
        with self.store.db:
            self.store.db.execute("UPDATE targets SET next_due=0")
        calls.clear()
        tick(self.store,self.archive,live=True,adapter=adapter,rounds=1)
        self.assertEqual(calls,["sync","tns"])
        self.assertGreater(self.store.db.execute("SELECT count(*) FROM attempts").fetchone()[0],len(review.TASKS))
    def test_scan_gap(self):
        self.assertEqual(self.store.enqueue("ztf",["ZTF26abcdefg"],[{"state":"budget_limit"}],1,2),"incomplete_window")
        self.assertIsNone(self.store.getmeta("watermark:ztf"))
        self.store.enqueue("ztf",["ZTF26abcdefg"],[{"state":"ok"}],1,2)
        self.assertEqual(self.store.getmeta("watermark:ztf"),2)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM inbox").fetchone()[0],1)
    def test_exclusive_lock(self):
        with exclusive(self.root/"run.lock"):
            with self.assertRaises(OSError):
                with exclusive(self.root/"run.lock"):
                    pass
    def test_archive_generated_only(self):
        self.store.import_archive(self.archive)
        self.enable_numbering()
        before=(self.archive/ROW["folder"]/"target.json").read_bytes()
        alias=self.store.allocate("ztf","ZTF26abcdefg")
        paths=prepare(self.archive,self.store)
        self.assertIn("targets.csv",paths)
        self.assertTrue((self.archive/"autonomous-agent/registry.json").exists())
        self.assertTrue((self.archive/(alias+"_ZTF26abcdefg")/"target.json").exists())
        self.assertEqual((self.archive/ROW["folder"]/"target.json").read_bytes(),before)
        self.store.import_archive(self.archive)
        self.assertEqual(len(self.store.summary()["targets"]),2)
        self.assertEqual(github_repo("https://github.com/a/b.git"),"a/b")
    def test_tns_timeout_is_not_resent(self):
        p=payload();e=queue(self.store,"sandbox","AS-001","version",p)
        def timeout(*args):
            raise TimeoutError()
        self.assertEqual(send(self.store,e,policy.digest(p),transport=timeout),"needs_reconciliation")
        with self.assertRaises(ValueError):
            send(self.store,e,policy.digest(p),transport=timeout)
    def test_tns_receipt_and_exact_reply(self):
        p=payload();e=queue(self.store,"sandbox","AS-001","version",p)
        def transport(mode,action,data):
            self.assertEqual(mode,"sandbox")
            if action=="set/bulk-report":
                return {"id_code":200,"data":{"report_id":123}}
            return {"id_code":200,"data":{"feedback":{"at_report":[{"100":{"message_id":100,"objname":"2026abc"},
                "at_rep":{"103":{"message_id":103}},"internal_ids":{"internal_name":"AS-001"}}]}}}
        self.assertEqual(send(self.store,e,policy.digest(p),transport=transport),"awaiting_reply")
        self.assertEqual(poll(self.store,e,transport=transport),"sandbox_confirmed")
        self.assertEqual(self.store.summary()["submitted"],0)
    def test_crash_recovery_and_production_fence(self):
        p=payload();e=queue(self.store,"sandbox","AS-001","version",p)
        with self.store.db:
            self.store.db.execute("UPDATE outbox SET state='sending'")
        recover(self.store)
        self.assertEqual(self.store.db.execute("SELECT state FROM outbox").fetchone()[0],"needs_reconciliation")
        with self.assertRaises(ValueError):
            queue(self.store,"production","AS-001","version",p)
    def test_tns_identity_exact(self):
        self.assertIsNone(tns_identity("1234",[{"objname":"2026abc","internal_names":"12345"}]))
        self.assertEqual(tns_identity("1234",[{"objname":"2026abc","internal_names":"1234, another"}]),"2026abc")
    def test_science_positive_path_is_candidate_not_classification(self):
        from astroscout.scientific_assessment import assess
        from astroscout.report_builder import build_report
        oid=ROW["object_id"]
        ts=datetime.now(timezone.utc).isoformat()
        rows=[{"r:diaObjectId":oid,"r:diaSourceId":str(171000000000000002+i),
               "r:visit":2026120100001+i*100000,"r:midpointMjdTai":61370.+i,
               "r:band":"r","r:psfFlux":1000.+i*1000,"r:psfFluxErr":10.,"r:snr":100.,
               "r:reliability":.95,"r:ra":20.,"r:dec":30.,"r:raErr":.00005,"r:decErr":.00005}
              for i in range(2)]
        snap={"oid":oid,"rows":rows,"fetched_utc":ts,"position":{"ra_deg":20.,"dec_deg":30.,"max_offset_arcsec":.1},
              "review":{"disposition":"review","independent_nights":2,"route":"extragalactic_candidate",
                        "strongest_evolution":{"band":"r","significance":8.,"delta_mag":.75,"n_nights":2}}}
        v=policy.source_version(rows,"Rubin")
        forced=[{"r:diaObjectId":oid,"r:diaForcedSourceId":str(171000000000000010+i),
                 "r:visit":2026112000001+i*100000,"r:midpointMjdTai":61360.+i,"r:psfFlux":0.,
                 "r:psfFluxErr":10.,"r:ra":20.,"r:dec":30.,"r:band":"r"} for i in range(3)]
        def r(state,**kw):return {"state":state,"version":v,"checked_utc":ts,**kw}
        from astropy.time import Time
        official={"authority":"official_api","attempts":[{"provider":"tns_authenticated","state":"no_match","results":[],
                  "query_ra_deg":20.,"query_dec_deg":30.,"radius_arcsec":10,"sha256":"b"*64}]}
        epochs=[{"state":"no_match","observer":"X05","epoch_jd":float(Time(x["r:midpointMjdTai"],format="mjd",scale="tai").utc.jd),
                 "query_ra_deg":20.,"query_dec_deg":30.,"sha256":"c"*64,"results":[]} for x in rows]
        results={"sync":r("complete"),"tns":r("no_match",response=official),
                 "minor_planet":r("complete",all_no_match=True,observer="X05",response=epochs),"broker_crosscheck":r("complete",response={"state":"complete","shared_source_ids":[x["r:diaSourceId"] for x in rows],
                     "compared_fields":3*len(rows),"conflicts":[],"response_sha256":"a"*64}),
                 "image":r("multi_night_point_source",response=[
                     {"source_id":x["r:diaSourceId"],"visit":str(x["r:visit"]),"night":x["r:visit"]//100000,
                      "row_digest":policy.digest(x),"native_psf":True,"status":"point_source_supported","astrometry_verified":True,
                      "mask_verified":True,"triplet_complete":True,"triplet":{k:{"source_id":x["r:diaSourceId"],
                      "oid":oid,"kind":k,"sha256":policy.digest([x["r:diaSourceId"],k])} for k in ("Difference","Science","Template")}}
                     for x in rows]),
                 "history":r("earlier_coverage",response=forced),
                 "catalogs":r("complete",response={k:[{"state":"no_match"}] for k in ("vsx","gaia","simbad","milliquas")})}
        a=assess(ROW,snap,results,v)
        d=policy.decide(ROW,snap,a,now=datetime.now(timezone.utc))
        self.assertEqual(d["grade"],"S")
        self.assertTrue(d["report_allowed"])
        cfg={"reporting_group_id":1,"data_source_group_id":2,"reporter":"Synthetic Fixture",
             "candidate_type_id":1,"abmag_id":1,"instrument_id":3,"filters":{"r":2}}
        report=build_report(ROW,{"snapshot":snap,"decision":d,"checks":a["checks"],"pending":[]},cfg)
        self.assertEqual(report["at_report"]["0"]["internal_name"],oid)
        results["image"]["response"][0]["mask_verified"]=False
        d=policy.decide(ROW,snap,assess(ROW,snap,results,v),now=datetime.now(timezone.utc))
        self.assertFalse(d["report_allowed"])
    def test_checkpoint_invalidates_previous_report(self):
        from astroscout.tns_outbox import fresh_ready
        self.store.import_archive(self.archive)
        alias=ROW["AS_alias"]
        old={"version":"old","decision":{"grade":"S","report_allowed":True},
             "report_payload":payload(),"checks":{"tns":{}},"pending":[]}
        with self.store.db:
            self.store.db.execute("UPDATE targets SET latest_json=? WHERE alias=?",(json.dumps(old),alias))
        self.store.checkpoint(alias,SNAP,{"sync":{"state":"complete"}})
        latest=json.loads(self.store.db.execute("SELECT latest_json FROM targets WHERE alias=?",(alias,)).fetchone()[0])
        self.assertTrue(latest["review_in_progress"])
        self.assertNotIn("report_payload",latest)
        self.assertNotIn("checks",latest)
        with self.assertRaisesRegex(ValueError,"review in progress"):
            fresh_ready(self.store,alias,"old")
    def test_offline_cli_does_not_poll(self):
        from unittest.mock import patch
        from astroscout.bot_runtime import main
        p=payload()
        event=queue(self.store,"sandbox","AS-001","version",p)
        with self.store.db:
            self.store.db.execute("UPDATE outbox SET state='awaiting_reply',remote_id='123' WHERE event=?",(event,))
        with patch("astroscout.tns_outbox.poll") as poller:
            self.assertEqual(main(["--archive",str(self.archive),"--state",str(self.state)]),0)
            poller.assert_not_called()
    def test_backup_and_labels(self):
        self.store.import_archive(self.archive)
        self.store.backup()
        self.store.export_labels()
        self.assertEqual(len(list((self.state/"backups").glob("*.sqlite3"))),1)
        self.assertIsNone(json.loads((self.state/"labels.json").read_text())[0]["label"])
    def test_reply_missing_identity_blocks(self):
        reply={"id_code":200,"data":{"feedback":[{"100":{"message_id":100,"objname":"2026abc"}}]}}
        self.assertEqual(parse_feedback(reply,"AS-001"),("needs_reconciliation",None))

if __name__=="__main__":
    unittest.main()
