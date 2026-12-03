import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from datetime import datetime,timezone,timedelta
import numpy as np
from astropy.time import Time
from astroscout import candidate_review as policy, survey_engine as survey
from astroscout.scientific_assessment import assess
from astroscout.evidence_graph import revision
from astroscout.bot_runtime import Store,xmo_review,exclusive
from astroscout.checkpoints import bind,restore,verify,commit
from astroscout.privacy import destinations
from scripts.benchmark_evidence_revision import fixture,inject,experiment,NOW,FAULTS
from test_bot_runtime import fixture as archive_fixture

class EvidenceTests(unittest.TestCase):
    def test_counterfactual_and_shared_observation(self):
        row,s,r,v=fixture()
        a=assess(row,s,r,v,now=NOW)
        self.assertTrue(policy.decide(row,s,a,now=NOW)["report_allowed"])
        g=a["evidence_graph"]
        claims={x["claim"]:x for x in g["claims"]}
        self.assertEqual(set(claims["identity"]["necessary_tasks"]),
            {"sync","image","history","minor_planet","broker_crosscheck","catalogs"})
        roots=[x for x in g["roots"] if {"sync","image","broker_crosscheck"}<=set(x["views"])]
        self.assertEqual(len(roots),2)
        self.assertTrue(all(x["physical_exposure_count"]==1 for x in roots))
        inject("exact_repeat",s,r)
        b=assess(row,s,r,v,now=NOW)
        self.assertTrue(policy.decide(row,s,b,now=NOW)["report_allowed"])
        self.assertEqual(g["roots"],b["evidence_graph"]["roots"])
    def test_persisted_snapshot_conflict_before_dedup(self):
        row,s,r,v=fixture()
        # Last row restores the original value, so dictionary overwrite
        # previously hid this contradictory measurement.
        s["rows"]=[dict(s["rows"][0],**{"r:psfFlux":99999.}),*s["rows"]]
        # Simulate a persisted snapshot inconsistent with its stored version.
        a=assess(row,s,r,v,now=NOW)
        self.assertIn("sync",a["evidence_graph"]["retry_tasks"])
        self.assertIn("conflicting_snapshot_source",[x["code"] for x in a["evidence_graph"]["issues"]])
        self.assertFalse(policy.decide(row,s,a,now=NOW)["report_allowed"])

    def test_raw_temporal_witness_and_counterfactual(self):
        from astroscout.temporal_witness import canonical_rows,witness
        row,s,r,v=fixture()
        rows=s["rows"]
        original=witness(rows)
        self.assertEqual(original["unique_quality_visits"],2)
        self.assertTrue(original["trend_threshold_pass"])
        self.assertEqual(original["surviving_perturbations"],0)
        duplicate=dict(rows[0],**{"r:diaSourceId":str(int(rows[0]["r:diaSourceId"])+40)})
        repeated=witness(rows+[duplicate]*10)
        self.assertEqual(repeated["unique_quality_visits"],2)
        self.assertEqual(repeated["strongest_evolution"],original["strongest_evolution"])
        bad=dict(duplicate,**{"r:psfFlux":100000.})
        self.assertTrue(canonical_rows(rows+[bad])[1])
    def test_repair_learning_observed_outcomes_only(self):
        from astroscout.repair_memory import observations,plan
        row,s,r,v=fixture()
        bad=copy.deepcopy(r)
        inject("catalog_conflict",s,bad)
        before=assess(row,s,bad,v,now=NOW)["evidence_graph"]
        good=copy.deepcopy(r)
        good["catalogs"]["checked_utc"]=(NOW+timedelta(seconds=10)).isoformat()
        after=assess(row,s,good,v,now=NOW+timedelta(seconds=10))["evidence_graph"]
        trials=observations(before,after)
        self.assertEqual(trials,[{"version":v,"task":"catalogs","code":"conflicting_catalogue_cone","success":1}])
        self.assertEqual(observations(before,before),[])
        self.assertEqual(observations(before,dict(after,version="changed")),[])
        graph={"issues":[{"task":"history","code":"a"},{"task":"catalogs","code":"b"}],"claims":[]}
        order=["sync","history","catalogs","image"]
        self.assertEqual(plan(order,graph,{("history","a"):(8,0),("catalogs","b"):(8,8)}),
                         ["sync","catalogs","history","image"])
        claims=[{"claim":"image","necessary_tasks":["history"]},
                {"claim":"identity","necessary_tasks":["history"]}]
        self.assertEqual(plan(order,graph,{("history","a"):(8,4),("catalogs","b"):(8,7)},prior_claims=claims),
                         ["sync","history","catalogs","image"])
    def test_tns_and_epoch_binding(self):
        row,s,r,v=fixture()
        r["tns"]["response"]["attempts"][0]["query_ra_deg"]+=1.
        self.assertIn("tns",assess(row,s,r,v,now=NOW)["evidence_graph"]["retry_tasks"])
        row,s,r,v=fixture()
        r["minor_planet"]["response"].pop()
        self.assertIn("minor_planet",assess(row,s,r,v,now=NOW)["evidence_graph"]["retry_tasks"])
    def test_withdrawal_and_faults(self):
        row,s,r,v=fixture()
        before=assess(row,s,r,v,now=NOW)["evidence_graph"]
        inject("catalog_conflict",s,r)
        after=assess(row,s,r,v,now=NOW)
        self.assertFalse(policy.decide(row,s,after,now=NOW)["report_allowed"])
        self.assertIn("catalogs",after["evidence_graph"]["retry_tasks"])
        self.assertIn("identity",[x["claim"] for x in revision(before,after["evidence_graph"])["withdrawn"]])
        for kind in FAULTS:
            with self.subTest(kind=kind):
                row,s,r,v=fixture()
                inject(kind,s,r)
                self.assertFalse(policy.decide(row,s,assess(row,s,r,v,now=NOW),now=NOW)["report_allowed"])

class DeploymentTests(unittest.TestCase):
    def test_nonempty_survey_cli(self):
        from test_survey_engine import OID,rubin
        rows=[rubin(123456789012345678,1),rubin(123456789012345679,2)]
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"out"
            def inspect(*args,**kwargs):
                return dict(survey.analyze("rubin",OID,rows,{"lookup_ok":True},Time(61369,format="mjd").mjd),
                    survey="rubin",oid=OID,mirror_state="mirror_no_match_only")
            with patch.object(survey,"discover_ztf",return_value=(set(),[{"state":"ok"}])), \
                 patch.object(survey,"discover_rubin",return_value=({OID},[{"state":"ok"}])), \
                 patch.object(survey,"inspect",side_effect=inspect):
                survey.main(["--output",str(out),"--tns-limit","0","--catalog-limit","0"])
            ranked=json.loads((out/"ranked.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ranked),1)
            self.assertIs(type(ranked[0]["recent_quality_detection"]),bool)
            self.assertEqual(json.loads((out/"manifest.json").read_text())["persistence_state"],"complete")
    def test_strict_json_and_failure_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"out";oid="123456789012345678"
            result={"oid":oid,"survey":"rubin","state":"candidate_review","recent_quality_detection":np.bool_(True),
                    "review":{"review_priority":np.float64(1.)},"rows":[{"r:diaSourceId":np.int64(123456789012345678)}]}
            with patch.object(survey,"discover_ztf",return_value=(set(),[{"state":"ok"}])), \
                 patch.object(survey,"discover_rubin",return_value=({oid},[{"state":"ok"}])), \
                 patch.object(survey,"inspect",return_value=copy.deepcopy(result)):
                survey.main(["--output",str(out),"--tns-limit","0","--catalog-limit","0"])
            rows=json.loads((out/"targets"/"rubin"/oid/"sources.json").read_text())
            self.assertEqual(rows[0]["r:diaSourceId"],123456789012345678)
            self.assertIs(json.loads((out/"ranked.json").read_text())[0]["recent_quality_detection"],True)
            with self.assertRaises(ValueError):survey.dump(Path(d)/"nan.json",{"x":np.float64(float("nan"))})
            out=Path(d)/"failed";result["bad"]=float("nan")
            with patch.object(survey,"discover_ztf",return_value=(set(),[{"state":"ok"}])), \
                 patch.object(survey,"discover_rubin",return_value=({oid},[{"state":"ok"}])), \
                 patch.object(survey,"inspect",return_value=result):
                with self.assertRaises(ValueError):
                    survey.main(["--output",str(out),"--tns-limit","0","--catalog-limit","0"])
            self.assertEqual(json.loads((out/"manifest.json").read_text())["persistence_state"],"failed")
    def test_xmo_default_deny_and_scoped_allow(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);row={"AS_alias":"AS-021","object_id":"XMO20261128J23062027P2243349","survey":"XMO"}
            (folder/"target.json").write_text(json.dumps({"ra_deg":20.,"dec_deg":30.}))
            with patch("astroscout.data.scientific_lookup.tns_lookup",return_value={"state":"no_match"}) as t, \
                 patch("astroscout.data.scientific_lookup.catalogs",return_value={}) as c:
                x=xmo_review(row,folder,{})
                self.assertEqual(x["results"]["tns"]["state"],"privacy_blocked")
                self.assertEqual(x["results"]["catalogs"]["state"],"privacy_blocked")
                t.assert_not_called();c.assert_not_called()
                grant={"schema":"astroscout-xmo-egress-v1","grants":[{"alias":row["AS_alias"],
                     "object_id":row["object_id"],"survey":"XMO","ra_deg":20.,"dec_deg":30.,
                     "expires_utc":(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),
                     "tasks":["tns"],"destinations":sorted(destinations("tns"))}]}
                x=xmo_review(row,folder,{},egress=grant)
                self.assertEqual(x["results"]["tns"]["state"],"no_match")
                self.assertEqual(x["results"]["catalogs"]["state"],"privacy_blocked")
                t.assert_called_once();c.assert_not_called()
                grant["grants"][0]["ra_deg"]=21.
                self.assertEqual(xmo_review(row,folder,{},egress=grant)["results"]["tns"]["state"],"privacy_blocked")
                self.assertEqual(t.call_count,1)
    def test_checkpoint_restore_numbering_and_stale(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/"archive";archive_fixture(archive)
            durable=root/"durable";state=root/"state"
            a=Store(state)
            try:
                a.import_archive(archive)
                with self.assertRaises(ValueError):a.allocate("ztf","ZTF26abcdefg")
                with exclusive(durable/"writer.lock"),patch("astroscout.checkpoints.canonical_archive"):
                    advance=bind(a,durable,archive,initialize=True,expected_head="a"*40)
                    first=a.allocate("ztf","ZTF26abcdefg")
                    self.assertEqual(first,"AS-002")
                    blob=state/"fits"/"sample.fits";blob.parent.mkdir();blob.write_bytes(b"test-image")
                    advance()
                    gen=verify(durable)[0]["generation"]
                    self.assertGreater(gen,1)
                    b1=a.backup();b2=a.backup()
                    self.assertNotEqual(b1,b2)
                    restore(durable,root/"fresh")
                    with self.assertRaises(ValueError):restore(durable,root/"fresh")
                    b=Store(root/"fresh")
                    try:
                        bind(b,durable,archive)
                        self.assertEqual((b.root/"fits/sample.fits").read_bytes(),b"test-image")
                        self.assertEqual(b.allocate("ztf","ZTF26abcdefg"),first)
                        self.assertEqual(b.allocate("ztf","ZTF26abcdefh"),"AS-003")
                        with self.assertRaisesRegex(ValueError,"stale checkpoint"):
                            commit(a,durable,gen)
                        self.assertGreater(verify(durable)[0]["generation"],gen)
                    finally:b.close()
            finally:a.close()
    def test_missing_checkpoint_and_corrupt_blob(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/"archive";archive_fixture(archive)
            durable=root/"durable";a=Store(root/"state")
            try:
                with patch("astroscout.checkpoints.canonical_archive"):
                    with self.assertRaises(ValueError):bind(a,durable,archive)
                    advance=bind(a,durable,archive,initialize=True,expected_head="a"*40)
                    p=a.root/"fits"/"test.fits";p.parent.mkdir();p.write_bytes(b"content")
                    advance()
                    m,_=verify(durable)
                    (durable/"blobs"/m["files"]["fits/test.fits"]).write_bytes(b"corrupted")
                    with self.assertRaisesRegex(ValueError,"corrupt checkpoint evidence"):verify(durable)
                    with self.assertRaises(ValueError):restore(durable,root/"new")
            finally:a.close()

if __name__=="__main__":unittest.main()
