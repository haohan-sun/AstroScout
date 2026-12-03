import json
import tempfile
import unittest
from pathlib import Path
from astroscout.review_agent import review_one, order_tasks, labels, TASKS, publish, audit, json_native
from test_candidate_review import ROW, SNAP, ROWS, NOW

class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.folder=Path(self.tmp.name)
        (self.folder/"cloud-followup").mkdir()
        (self.folder/"cloud-followup/latest.json").write_text(json.dumps(SNAP))
    def tearDown(self):
        self.tmp.cleanup()
    def test_retry_and_advisor(self):
        calls=[]
        def adapter(task,row,snap):
            calls.append(task)
            if task=="sync":
                return {"state":"complete","snapshot":SNAP}
            if task=="broker_crosscheck":
                ids=[str(x["r:diaSourceId"]) for x in snap["rows"]]
                return {"state":"complete","response":{"state":"complete","shared_source_ids":ids,
                    "compared_fields":3*len(ids),"conflicts":[],"response_sha256":"a"*64}}
            if task=="catalogs" and calls.count(task)==1:
                return {"state":"incomplete"}
            return {"state":"complete"}
        r=review_one(ROW,self.folder,adapter,rounds=3,advisor=lambda *x:["delete","catalogs"])
        self.assertEqual(calls.count("catalogs"),2)
        self.assertEqual(calls.count("sync"),1)
        self.assertEqual(set(calls),set(TASKS))
        self.assertEqual(r["pending"],[])
        self.assertFalse(r["decision"]["report_allowed"])
    def test_refresh_invalidates_old_checks(self):
        calls=[]
        fresh=dict(SNAP,rows=ROWS+[{"r:diaObjectId":ROW["object_id"],"r:diaSourceId":"171000000000000004"}])
        def adapter(task,row,snap):
            calls.append(task)
            if task=="sync":
                return {"state":"unavailable"} if calls.count(task)==1 else {"state":"complete","snapshot":fresh}
            return {"state":"complete"}
        r=review_one(ROW,self.folder,adapter,rounds=2)
        self.assertNotEqual(r["version"],r["initial_version"])
        self.assertEqual(calls.count("image"),1)
        self.assertEqual(calls[:2],["sync","sync"])
        self.assertTrue(all(x["version"]==r["version"] for x in r["results"].values()))
    def test_sync_failure_defers_dependent_queries(self):
        for reason,n in (("unavailable",3),("rate_limited",1)):
            calls=[]
            def adapter(task,row,snap):
                calls.append(task)
                return {"state":reason}
            r=review_one(ROW,self.folder,adapter,rounds=3)
            self.assertEqual(calls,["sync"]*n)
            self.assertFalse(r["decision"]["report_allowed"])
            self.assertEqual(set(r["pending"]),set(TASKS))
    def test_missing_not_negative(self):
        r=review_one(ROW,self.folder)
        self.assertIsNone(labels([ROW],[r],[])[0]["label"])
        self.assertEqual(set(r["pending"]),set(TASKS))
        self.assertFalse(r["decision"]["report_allowed"])
    def test_untrusted_advice(self):
        self.assertEqual(order_tasks(["sync","tns","image"],lambda *x:["image","shell","image"],{}),["sync","image","tns"])
    def test_unindexed_blocks_publication(self):
        report={"audit":{"duplicate_aliases":[],"metadata_mismatches":[],"unindexed_numbered_folders":["AS-999_unknown"]}}
        with self.assertRaises(ValueError):
            publish(self.folder,report)
    def test_official_negative_requires_sync(self):
        def adapter(task,row,snap):
            if task=="tns":
                return {"state":"no_match","response":{"authority":"official_api"}}
            return {"state":"unavailable"}
        r=review_one(ROW,self.folder,adapter,rounds=1)
        self.assertNotIn("tns",r["checks"])
    def test_native_scalar(self):
        # dependency-free policy CI; actual NumPy scalars covered by live smoke
        self.assertEqual(json_native({"id":171000000000000001,"flag":True}),{"id":171000000000000001,"flag":True})
    def test_legacy_missing_alias(self):
        row=dict(ROW)
        target=self.folder/row["folder"]
        target.mkdir()
        (target/"target.json").write_text(json.dumps({k:v for k,v in row.items() if k!="AS_alias"}))
        a=audit(self.folder,[row])
        self.assertEqual(a["legacy_missing_alias"],[row["AS_alias"]])
        self.assertEqual(a["metadata_mismatches"],[])

if __name__=="__main__":
    unittest.main()
