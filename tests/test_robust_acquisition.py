import unittest,tempfile,copy
from pathlib import Path
from datetime import datetime,timezone
from astroscout.acquisition import TASKS,Planner,BITS
from astroscout.robust_acquisition import RobustPlanner,build
from astroscout.ztf_witness import witness
from scripts.benchmark_acquisition import evaluation,mixture
from scripts.benchmark_evidence_revision import fixture
from astroscout.review_agent import review_one

class RobustTests(unittest.TestCase):
    def test_single_model_zero_contamination_recovers_nominal(self):
        m=Planner({t:.6 for t in TASKS})
        r=RobustPlanner([m],epsilon=0)
        for b in (0,4,8,12,16,22):
            self.assertAlmostEqual(m.choose([],TASKS,b)[1],r.choose([],TASKS,b)[1])
    def test_lower_bound_for_each_member_distribution(self):
        p=[.9,.8,.2,.2,.9,.8];q=[.2,.2,.9,.9,.2,.2]
        models=[Planner(dict(zip(TASKS,a))) for a in (p,q)]
        robust=RobustPlanner(models,epsilon=.1)
        for b in (4,8,12,16,22):
            bound=robust.choose([],TASKS,b)[1]
            for a in (p,q):
                actual=evaluation(robust,"exact",mixture([(1.,a)]),b)[0]
                self.assertLessEqual(bound,actual+1e-9)
    def test_recent_and_global_models_and_invalid_config(self):
        m,meta=build([0,63]*40+[12,51]*16)
        self.assertGreaterEqual(meta["model_count"],2)
        self.assertEqual(meta["recent_n"],32)
        lo,hi=m.interval(BITS["image"],0,0)
        self.assertTrue(0<=lo<=hi<=1)
        with self.assertRaises(ValueError):RobustPlanner([],epsilon=.1)
    def test_experimental_budget_does_not_grant_permission(self):
        row,s,r,v=fixture(now=datetime.now(timezone.utc))
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def adapter(t,*args):
                calls.append(t)
                return {"state":"complete","snapshot":s} if t=="sync" else copy.deepcopy(r[t])
            x=review_one(row,Path(d),adapter,acquisition_budget=5,acquisition_robust=True)
            self.assertTrue(x["acquisition"]["robust"])
            self.assertFalse(x["decision"]["report_allowed"])
            self.assertEqual(calls[0],"sync")
            self.assertEqual(len(calls),len(set(calls)))
            with self.assertRaises(ValueError):review_one(row,Path(d),adapter,acquisition_robust=True)

def zrow(sid,mjd,mag,fid=1,err=.02):
    return {"candid":str(sid),"mjd":mjd,"magpsf":mag,"sigmapsf":err,
            "drb":.99,"fid":fid,"isdiffpos":"1","ra":20.,"dec":30.}
class ZtfWitnessTests(unittest.TestCase):
    def test_same_band_and_no_duplicate_night_inflation(self):
        a=zrow(1,60000.6,18.)
        b=zrow(2,60001.6,19.)
        w=witness([a,b])
        self.assertTrue(w["trend_threshold_pass"])
        self.assertEqual(w["pair_count"],1)
        self.assertEqual(witness([a,b,a])["strongest"],w["strongest"])
        self.assertFalse(witness([a,dict(b,fid=2)])["trend_threshold_pass"])
        self.assertFalse(witness([a,dict(b,mjd=60000.7)])["trend_threshold_pass"])
    def test_injected_source_conflict_and_counterfactual(self):
        a=zrow(1,60000.6,18.);b=zrow(2,60001.6,19.)
        w=witness([a,b,dict(a,magpsf=20.)])
        self.assertTrue(w["conflicts"])
        self.assertFalse(w["trend_threshold_pass"])
        w=witness([a,b,zrow(3,60002.6,20.)])
        self.assertEqual(w["pair_count"],3)
        self.assertTrue(all(x["survives"] for x in w["leave_night_out"]))
    def test_quality_and_bounded_coverage(self):
        a=zrow(1,60000.6,18.)
        self.assertEqual(witness([a,dict(zrow(2,60001.6,20.),fid=1.5)])["pair_count"],0)
        self.assertFalse(witness([a,dict(zrow(2,60001.6,20.),isdiffpos="0")])["trend_threshold_pass"])
        w=witness([zrow(i,60000.6+i,18+i*.1) for i in range(10)],max_nights=3)
        self.assertFalse(w["coverage_complete"])
        self.assertEqual(w["tested_nights"],3)
if __name__=="__main__":unittest.main()
