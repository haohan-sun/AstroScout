import copy
import itertools
import json
import tempfile
import unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch
from astroscout.bot_runtime import Store
from astroscout import candidate_review as policy
from astroscout.prospective import configure,read_decisions,label_map,bounds,record
from astroscout.scientific_assessment import assess
from scripts.benchmark_evidence_revision import fixture,inject

def pred(i,a,b,available=True):
    return {"decision_id":str(i),"current_admit":bool(a),"baseline_admit":bool(b),
            "comparator_available":available,"decision_utc":"2026-12-03T00:00:00+00:00"}

def adjudication(ident,y):
    return {"decision_id":ident,"label":y,"source":"independent_adjudication","blinded":True,
            "evidence_ref":"synthetic test fixture","adjudicated_utc":"2026-12-04T00:00:00+00:00"}

class ProspectiveTests(unittest.TestCase):
    def test_exact_partial_identification_exhaustive(self):
        rows=[pred(0,1,1),pred(1,1,0),pred(2,0,1),pred(3,0,0)]
        for states in itertools.product((None,0,1),repeat=4):
            observed={str(i):v for i,v in enumerate(states) if v is not None}
            missing=[i for i,v in enumerate(states) if v is None]
            possible=[]
            for ys in itertools.product((0,1),repeat=len(missing)):
                full=dict(observed,**{str(i):y for i,y in zip(missing,ys)})
                possible.append(bounds(rows,full)["policies"])
            partial=bounds(rows,observed)["policies"]
            for k in ("current_admit","baseline_admit"):
                for metric in ("false_clearance_bounds","deferred_positive_fraction_bounds","recall_bounds"):
                    vals=[x[k][metric][0] for x in possible if x[k][metric][0] is not None]
                    self.assertEqual(partial[k][metric],[min(vals),max(vals)] if vals else [None,None])
            vals=[x["paired_binary_decision_error_difference"]["current_minus_baseline_bounds"][0] for x in possible]
            self.assertEqual(partial["paired_binary_decision_error_difference"]["current_minus_baseline_bounds"],[min(vals),max(vals)])
    def test_disagreement_audit_optimal_width(self):
        from astroscout.prospective import audit_priority
        rows=[pred(i,i%4 in (0,1),i%4 in (0,2)) for i in range(12)]
        labels={"1":1}
        before=bounds(rows,labels)["policies"]["paired_binary_decision_error_difference"]
        chosen=audit_priority(rows,labels,3,"fixed")
        self.assertEqual(len(chosen),3)
        self.assertTrue(all(r["current_admit"]!=r["baseline_admit"] for r in chosen))
        labels.update({r["decision_id"]:0 for r in chosen})
        after=bounds(rows,labels)["policies"]["paired_binary_decision_error_difference"]
        width=lambda x:x["current_minus_baseline_bounds"][1]-x["current_minus_baseline_bounds"][0]
        self.assertAlmostEqual(width(before)-width(after),2*3/12)
    def test_missing_labels_and_unavailable_comparator(self):
        rows=[pred(0,1,0,False),pred(1,0,1),pred(2,0,0)]
        result=bounds(rows,{})["policies"]
        self.assertEqual(result["current_admit"]["false_clearance_bounds"],[0.,1.])
        self.assertEqual(result["baseline_admit"]["n"],2)
        self.assertEqual(result["paired_binary_decision_error_difference"]["current_minus_baseline_bounds"],[-.5,.5])
        self.assertEqual(bounds([], {})["policies"]["current_admit"]["coverage"],None)
    def test_blind_independent_label_gate(self):
        rows=[pred(0,0,1)]
        x=adjudication("0",1)
        self.assertEqual(label_map(rows,[x]),{"0":1})
        for bad in (dict(x,source="tns_report"),dict(x,blinded=False),dict(x,label=True),
                    dict(x,adjudicated_utc="2026-12-02T00:00:00+00:00"),dict(x,decision_id="1")):
            with self.assertRaises(ValueError):label_map(rows,[bad])
        with self.assertRaises(ValueError):label_map(rows,[x,x])
    def test_preregister_record_restart_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);store=Store(root)
            t=datetime.now(timezone.utc)
            spec={"study_id":"trial","start_utc":(t+timedelta(seconds=1)).isoformat(),
                  "end_utc":(t+timedelta(days=1)).isoformat()}
            configure(store,spec,now=t)
            with self.assertRaises(ValueError):configure(store,dict(spec,end_utc=(t+timedelta(days=2)).isoformat()),now=t)
            at=t+timedelta(seconds=2)
            row,s,r,v=fixture(now=at)
            with store.db:store._register(row,"archive",at.timestamp())
            inject("catalog_conflict",s,r)
            a=assess(row,s,r,v,now=at)
            result={"snapshot":s,"results":r,"version":v,"assessment":a,
                    "decision":policy.decide(row,s,a,now=at),"pending":["catalogs"]}
            store.finish(row["AS_alias"],result,at=at.timestamp())
            _,rows=read_decisions(store.db,"trial")
            self.assertEqual(len(rows),1)
            self.assertFalse(rows[0]["current_admit"]);self.assertTrue(rows[0]["baseline_admit"])
            h=rows[0]["decision_id"]
            store.close();store=Store(root)
            try:
                store.finish(row["AS_alias"],dict(result,decision=dict(result["decision"],report_allowed=True)),at=at.timestamp()+1)
                self.assertEqual(read_decisions(store.db,"trial")[1][0]["decision_id"],h)
                with store.db:store.db.execute("UPDATE prospective_decisions SET payload='{}'")
                with self.assertRaises(ValueError):read_decisions(store.db,"trial")
            finally:store.close()
    def test_runtime_failure_and_code_change(self):
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d));t=datetime.now(timezone.utc)
            spec={"study_id":"trial","start_utc":t.isoformat(),"end_utc":(t+timedelta(days=1)).isoformat()}
            try:
                configure(store,spec,now=t)
                row,s,r,v=fixture(now=t)
                with store.db:
                    store._register(row,"archive",t.timestamp())
                    with patch("astroscout.prospective.fingerprint",return_value="changed"):
                        record(store,row["AS_alias"],None,t.timestamp(),runtime_error="TimeoutError")
                    self.assertEqual(store.getmeta("prospective_error"),"code_fingerprint_changed")
                    record(store,row["AS_alias"],None,t.timestamp(),runtime_error="TimeoutError")
                _,rows=read_decisions(store.db,"trial")
                self.assertEqual(rows,[])
            finally:store.close()
    def test_runtime_failure_is_enrolled(self):
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d));t=datetime.now(timezone.utc)
            spec={"study_id":"trial","start_utc":t.isoformat(),"end_utc":(t+timedelta(days=1)).isoformat()}
            try:
                configure(store,spec,now=t)
                row,s,r,v=fixture(now=t)
                with store.db:
                    store._register(row,"archive",t.timestamp())
                    record(store,row["AS_alias"],None,t.timestamp(),runtime_error="TimeoutError")
                _,rows=read_decisions(store.db,"trial")
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]["runtime_error"],"TimeoutError")
                self.assertFalse(rows[0]["current_admit"])
            finally:store.close()

if __name__=="__main__":unittest.main()
