import unittest,tempfile
from pathlib import Path
import numpy as np
from astroscout.prefix_features import features
from astroscout.research_stopping import StopPolicy,state
from scripts.benchmark_value_stopping import spatial_audit
from astroscout.prospective import coverage_audit
from astroscout.bot_runtime import Store
class ValueTests(unittest.TestCase):
    def test_future_scores_not_accessed_by_current_state(self):
        p=np.array([[.1,.2,.3,.4],[.7,.8,.9,.99]])
        c=np.tile([6,12,24,64],(2,1))
        x=state(p,c,1)
        p[:,2:]=np.nan;c[:,2:]=0
        np.testing.assert_array_equal(x,state(p,c,1))
    def test_prefix_descriptor_finite_and_future_rejected(self):
        a=(40.,10.,1.);p=[(float(i*5),0.,1.) for i in range(8)]
        self.assertTrue(np.all(np.isfinite(features(a,p))))
        with self.assertRaises(ValueError):features(a,p+[(40.,1.,1.)])
    def test_stopping_cost_and_future_invariance_when_stopped(self):
        rng=np.random.default_rng(20);y=np.repeat([0,1],120)
        p=np.clip(y[:,None]+rng.normal(0,.12,(240,4)),.001,.999)
        c=np.tile([6,12,24,64],(240,1))
        m=StopPolicy(price=.008).fit(p,c,y)
        a,b=m.predict(p,c)
        early=b==6
        self.assertTrue(early.any())
        pp=p.copy();pp[early,1:]=.5
        aa,bb=m.predict(pp,c)
        np.testing.assert_array_equal(a[early],aa[early]);np.testing.assert_array_equal(b[early],bb[early])
        self.assertTrue(np.all(b<=64))
    def test_spatial_grouping_and_conflicting_labels(self):
        rows=[{"oid":"a","label":0,"anchor_jd":2458200.,"position":[359.99999,0.]},
              {"oid":"b","label":0,"anchor_jd":2459500.,"position":[0.,0.]},
              {"oid":"c","label":1,"anchor_jd":2459500.,"position":[20.,0.]}]
        clean,a=spatial_audit(rows)
        self.assertEqual({r["oid"] for r in clean},{"a","c"})
        self.assertEqual(a["cross_partition_groups"],1)
        rows[1]["label"]=1
        clean,a=spatial_audit(rows)
        self.assertEqual([r["oid"] for r in clean],["c"])
    def test_inbox_coverage_not_confused_with_alert_stream(self):
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d))
            try:
                with store.db:
                    store.db.executemany("INSERT INTO inbox(survey,oid,first_seen,next_due,state) VALUES (?,?,?,?,?)",
                        [("rubin","1",100.,100.,"registered"),("rubin","2",120.,120.,"pending"),("ztf","3",50.,50.,"pending")])
                spec={"start_utc":"1970-01-01T00:01:30+00:00","end_utc":"1970-01-01T00:03:00+00:00"}
                rows=[{"survey":"rubin","oid":"1","decision_utc":"1970-01-01T00:02:10+00:00",
                       "local_inbox_first_seen_utc":"1970-01-01T00:01:40+00:00"}]
                r=coverage_audit(store.db,spec,rows)
                self.assertEqual(r["survey"]["rubin"]["local_inbox_objects"],2)
                self.assertEqual(r["survey"]["rubin"]["not_enrolled_from_inbox"],1)
                self.assertEqual(r["survey"]["rubin"]["median_local_queue_to_decision_seconds"],30.)
                self.assertEqual(r["survey"]["ztf"]["local_inbox_objects"],0)
            finally:store.close()
if __name__=="__main__":unittest.main()
