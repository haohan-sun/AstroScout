import unittest
import numpy as np
from astroscout.aea_temporal import temporal_features
from astroscout.aea_real_runtime import RealModel
from astroscout.aea import Encoder,MLP
from astroscout.aea_runtime import EvidenceResult
from astroscout.aea_conditional import train_conditional,allowed
from astroscout.aea_live_budget import ProviderCost,estimate_costs,run_budgeted
from scripts.prepare_aea_temporal import transform
from scripts.prepare_aea_real import quality

def row(t,band=1,mag=18,tag="valid"):
    return {"i:jd":t+2400000.5,"i:fid":band,"i:magpsf":mag,"i:sigmapsf":.05,"i:drb":.99,"i:isdiffpos":"t","d:tag":tag,"i:diffmaglim":20.5}

class Phase3Test(unittest.TestCase):
    def test_time_kernel_empty(self):
        a=temporal_features([],[],[],[],"early").reshape(4,8)
        self.assertTrue((a[:,0]==0).all())
        self.assertTrue(np.isnan(a[:,1:6]).all())
        self.assertTrue((a[:,6]==0).all())
    def test_limits_separate(self):
        a=temporal_features([],[],[],[[1,20]],"early").reshape(4,8)
        self.assertTrue((a[:,0]==0).all())
        self.assertTrue((a[:,6]>0).any())
        self.assertTrue(np.isnan(a[:,1]).all())
    def test_time_censor(self):
        r=[row(60000),row(60002,2),row(60007,3),row(60031)]
        x,s=transform(r)
        r[-1]["i:magpsf"]=10;v,_=transform(r);np.testing.assert_array_equal(x,v)
        r[-2]["i:magpsf"]=10;v,_=transform(r);np.testing.assert_array_equal(x[:s[3,1]],v[:s[3,1]])
    def test_conditional_training(self):
        rng=np.random.default_rng(4)
        s=rng.normal(size=(2,4,8,6)).astype(np.float32)
        l=np.ones((2,4,8),np.float32);l[:,1]=.6;l[:,2]=.7;l[:,3]=.4
        policy,n=train_conditional(s,l,[1,2],seed=2,epochs=2)
        self.assertGreater(n,0)
        pred=policy.predict(np.column_stack([s[0,0],np.ones(8)/3]))
        self.assertEqual(pred.shape,(8,4))
        self.assertTrue(np.isfinite(pred).all())
        self.assertEqual(allowed(1,1,[1,2]),[])
    def test_provider_cost_and_budget(self):
        c=estimate_costs([{"action":"x","seconds":2.,"status":"ok"},
                          {"action":"x","seconds":4.,"status":"failed"},
                          {"action":"x","seconds":99.,"status":"ok","cache_hit":True}])
        self.assertAlmostEqual(c["x"].seconds,3.8)
        self.assertAlmostEqual(c["x"].success_probability,.5)
        t=[0.];called=[]
        def fn(k):
            def call():
                called.append(k);t[0]+=2;return {"status":"no_match","bytes":5}
            return call
        r=run_budgeted({"x":fn("x"),"y":fn("y")},{"x":ProviderCost(2,1,3),"y":ProviderCost(4,1,3)},
                       lambda k,e:1.,3.,clock=lambda:t[0])
        self.assertEqual(called,["x"])
        self.assertEqual(r["actions"][0]["status"],"no_match")
        self.assertEqual(r["wall_seconds"],2.)
    def test_real_runtime_does_not_query_future(self):
        m=RealModel();m.classes=("a","b");m.actions=("reference_context","pretrigger_history","early_i");m.n=3
        m.costs=np.array([1,2,2]);m.B=5;m.temp=1.
        x=np.arange(16,dtype=float).reshape(2,8);m.enc=Encoder(x,[(0,2),(2,4),(4,6),(6,8)],[0,1])
        m.classifier=MLP(24,2).predict;m.policy=MLP(28,4)
        for v in m.policy.params:v.fill(0)
        m.policy.params[-1][:]=[1,2,3,100]
        called=[]
        def get(k):
            def f():
                called.append(k);return EvidenceResult("no_coverage")
            return f
        r=m.run(x[0,:2],{k:get(k) for k in [*m.actions,"later_photometry"]},3)
        self.assertEqual(called,["early_i","reference_context"])
        self.assertEqual(r["spent"],3)
    def test_overrun_report(self):
        t=[0.]
        def f():
            t[0]+=4
            return {"status":"failed"}
        r=run_budgeted({"a":f},{"a":ProviderCost(1,1,2)},lambda k,e:1.,2.,clock=lambda:t[0])
        self.assertEqual(r["overrun_seconds"],2)
        self.assertEqual(r["actions"][0]["status"],"failed")
if __name__=="__main__":unittest.main()
