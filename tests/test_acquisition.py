import copy
import itertools
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from astroscout.acquisition import TASKS,BITS,COSTS,Planner,fit_cohorts,mask
from astroscout.review_agent import review_one
from astroscout.bot_runtime import Store
from scripts.benchmark_evidence_revision import fixture

def execute(planner,scenario,budget,method="exact",available=TASKS):
    obs={};resolved=set();cost=0
    while True:
        task,_=planner.choose(resolved,available,budget-cost,method,observed=obs)
        if task is None:break
        cost+=planner.costs[task]
        obs[task]=bool(scenario&BITS[task])
        if obs[task]:resolved.add(task)
    return planner.utility(mask(resolved)),cost,obs

class AcquisitionTests(unittest.TestCase):
    def test_complementarity_lookahead(self):
        p={t:1. for t in TASKS}
        costs={t:2 for t in TASKS}
        planner=Planner(p,costs,[(("tns",),1.),(("history","image"),10.)])
        task,value=planner.choose([],TASKS,4)
        self.assertIn(task,("history","image"))
        self.assertEqual(value,10.)
        self.assertEqual(execute(planner,63,4)[0],10.)
        self.assertLess(execute(planner,63,4,"greedy")[0],10.)
    def test_exact_expected_value_joint_and_independent(self):
        scenarios=[1.+(20 if m in (0,63,12,51) else 0) for m in range(64)]
        for joint in (None,scenarios):
            p={t:.5 for t in TASKS}
            planner=Planner(p,scenarios=joint)
            for budget in (0,4,9,16,22):
                _,expected=planner.choose([],TASKS,budget)
                vals=[execute(planner,m,budget) for m in range(64)]
                weights=joint or [1.]*64
                measured=sum(w*x[0] for w,x in zip(weights,vals))/sum(weights)
                self.assertAlmostEqual(expected,measured,places=9)
                self.assertTrue(all(x[1]<=budget for x in vals))
    def test_conditioning_and_unseen_scenario(self):
        p,weights=fit_cohorts([63]*50+[0]*50)
        planner=Planner(p,scenarios=weights)
        a=planner._conditional(BITS["image"],BITS["history"],0)
        b=planner._conditional(BITS["image"],0,BITS["history"])
        self.assertGreater(a,.9);self.assertLess(b,.1)
        self.assertGreater(planner._conditional(BITS["image"],BITS["history"],BITS["tns"]),0)
    def test_joint_model_admission_and_fallback(self):
        from astroscout.acquisition import model_selection
        self.assertIsNone(model_selection([63]*12)[1])
        self.assertIsNotNone(model_selection([0,63]*40)[1])
        # Training regime favors all-or-none; validation contains opposite patterns.
        p,w,meta=model_selection([0,63]*40+[21,42]*10)
        self.assertIsNone(w)
        self.assertEqual(meta["reason"],"heldout_independent_fallback")
    def test_budget_is_not_reporting_permission(self):
        row,s,r,v=fixture(now=datetime.now(timezone.utc))
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def adapter(task,*args):
                calls.append(task)
                if task=="sync":return {"state":"complete","snapshot":s}
                return copy.deepcopy(r[task])
            x=review_one(row,Path(d),adapter,rounds=3,acquisition_budget=5)
            self.assertEqual(calls[0],"sync")
            self.assertEqual(len(calls),len(set(calls)))
            self.assertLessEqual(sum(COSTS[t] for t in calls if t!="sync"),5)
            self.assertFalse(x["decision"]["report_allowed"])
            self.assertTrue(x["pending"])
            self.assertNotIn("acquisition_observation",x)
            calls.clear()
            x=review_one(row,Path(d),adapter,rounds=1)
            self.assertEqual(x["acquisition_observation"]["mask"],63)
            self.assertEqual(len(calls),7)
    def test_sync_failure_no_costly_queries(self):
        row,s,r,v=fixture(now=datetime.now(timezone.utc))
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def adapter(task,*args):
                calls.append(task);return {"state":"unavailable"}
            x=review_one(row,Path(d),adapter,acquisition_budget=100)
            self.assertEqual(calls,["sync"])
            self.assertFalse(x["decision"]["report_allowed"])
    def test_heldout_replay_requires_strict_time_separation(self):
        from scripts.evaluate_acquisition_cohorts import evaluate
        self.assertEqual(evaluate([(i,63) for i in range(20)])["state"],"insufficient_cohorts")
        self.assertEqual(evaluate([(0,63)]*45)["state"],"insufficient_time_separation")
        result=evaluate([(i,63 if i%2 else 0) for i in range(50)])
        self.assertEqual(result["state"],"evaluated")
        self.assertEqual((result["train"],result["test"]),(35,15))
        self.assertTrue(result["metrics"]["12"]["selected_exact"]["mean_cost_tokens"]<=12)
        self.assertNotIn("oracle_joint",result["metrics"]["12"])
    def test_cohort_version_dedup_and_exclusion(self):
        row,s,r,v=fixture(now=datetime.now(timezone.utc))
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d))
            try:
                with store.db:store._register(row,"archive",0.)
                def adapter(task,*args):
                    return {"state":"complete","snapshot":s} if task=="sync" else copy.deepcopy(r[task])
                x=review_one(row,Path(d),adapter,rounds=1)
                store.finish(row["AS_alias"],x);store.finish(row["AS_alias"],x)
                self.assertEqual(store.acquisition_cohorts("other","rubin"),[63])
                self.assertEqual(store.acquisition_cohorts(row["AS_alias"],"rubin"),[])
                self.assertEqual(store.acquisition_cohorts("other","ztf"),[])
            finally:store.close()

if __name__=="__main__":unittest.main()
