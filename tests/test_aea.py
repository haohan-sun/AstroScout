import unittest
import numpy as np
from astroscout.aea import (Encoder,ACQUIRED,FAILED,status_for,eligible,COSTS,
    counterfactual_targets,choose_actions,risk_decision,MLP)
from scripts.prepare_aea_plasticc import extract
from scripts.train_aea import split_objects,rollout,N_MASK
from astroscout.aea_runtime import AcquisitionModel,EvidenceResult

class AEATest(unittest.TestCase):
    def test_hidden_evidence_invariance(self):
        x=np.arange(30,dtype=float).reshape(3,10)
        enc=Encoder(x,[(0,2),(2,4),(4,6),(6,8),(8,10)],np.array([0,1]))
        status=status_for(0,3)
        y=x.copy();y[:,2:]=10000
        np.testing.assert_array_equal(enc.transform(x,status),enc.transform(y,status))
    def test_failed_is_not_missing(self):
        x=np.arange(30,dtype=float).reshape(3,10)
        enc=Encoder(x,[(0,2),(2,4),(4,6),(6,8),(8,10)],np.array([0,1]))
        a=status_for(1,3,np.ones((3,4),bool))
        b=status_for(0,3)
        self.assertEqual(a[0,0],FAILED)
        self.assertFalse(np.array_equal(enc.transform(x,a),enc.transform(x,b)))
    def test_censoring(self):
        a=np.array([[90,1,-1,1,0],[100,1,10,1,1],[102,2,11,1,1],
                    [107,4,15,1,1],[131,2,100,1,1]],float)
        x,slices,t0=extract(a,.1,.01)
        a[-1,2]=1e12
        xx,_,_=extract(a,.1,.01)
        np.testing.assert_array_equal(x,xx)
        self.assertEqual(t0,100)
    def test_budget_and_stop(self):
        self.assertEqual(eligible(0,1),[0])
        self.assertEqual(eligible(1,1),[])
        self.assertIsNone(choose_actions(0,2,[-1,-2,-3,-4]))
        self.assertEqual(choose_actions(0,2,[.1,.9,.3,10]),1)
    def test_counterfactual(self):
        losses=np.full((16,1),1.,np.float32);losses[1]=.7;losses[3]=.1
        q=counterfactual_targets(losses,3,penalty=0)
        self.assertAlmostEqual(float(q[3,0,0,0]),.9,places=6)
        self.assertTrue(np.isnan(q[1,0,0,1]))
    def test_split_disjoint(self):
        y=np.tile(np.arange(6),20);splits=split_objects(y,42)
        self.assertEqual(len(np.unique(np.concatenate(splits))),len(y))
        self.assertEqual(sum(map(len,splits)),len(y))
    def test_rollout_budget(self):
        n=20
        ps=np.full((N_MASK,n,6),1/6,np.float32);zs=np.zeros((N_MASK,n,5),np.float32)
        y=np.arange(n)%6;fail=np.zeros((n,4),bool)
        r=rollout(ps,zs,y,fail,3,"fixed",order=[0,1,2,3])
        self.assertLessEqual(r["mean_cost"],3)
    def test_runtime_only_calls_eligible_providers(self):
        x=np.arange(30,dtype=float).reshape(3,10)
        enc=Encoder(x,[(0,2),(2,4),(4,6),(6,8),(8,10)],np.array([0,1]))
        c=MLP(28,6);p=MLP(36,4)
        for a in p.params:a.fill(0)
        p.params[-1][:]=[1,2,3,100]
        model=AcquisitionModel(enc,c,p,1.)
        called=[]
        def get(name):
            def fn():
                called.append(name);return EvidenceResult("failed",detail="test")
            return fn
        providers={name:get(name) for name in ("host_photoz","pretrigger_history","early_multiband","later_photometry")}
        out=model.run(x[0,:2],providers,3,available={"host_photoz","pretrigger_history"})
        self.assertEqual(called,["pretrigger_history","host_photoz"])
        self.assertEqual(out["spent"],3)
        self.assertEqual(out["actions"][0]["status"],"failed")
    def test_report_defer(self):
        self.assertEqual(risk_decision([.3,.2,.2,.1,.1,.1]),"DEFER")
        self.assertEqual(risk_decision([.85,.03,.03,.03,.03,.03]),"SN")
if __name__=="__main__":unittest.main()
