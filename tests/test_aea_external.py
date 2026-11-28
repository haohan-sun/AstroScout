import unittest
import numpy as np
from astroscout.aea_external import catalog_features,SIZES
from astroscout.aea_external_policy import ExternalClassifier,ExternalAEA,mask_status,get_states
from astroscout.aea_runtime import EvidenceResult
from astroscout.aea import Encoder,MLP
from astroscout.aea_conditional import train_conditional

class ExternalTest(unittest.TestCase):
    def test_empty_catalog_distinct_from_failure(self):
        x=catalog_features([],"gaia",0.,0.)
        self.assertEqual(x.shape,(SIZES[0],));self.assertEqual(x[0],0.)
        self.assertTrue(np.isnan(x[1:]).all())
        self.assertEqual(mask_status(1,np.array([[False,False,False]]))[0,0],1)
        self.assertEqual(mask_status(1,np.array([[True,False,False]]))[0,0],2)
    def test_nearest_ps1_ra_wrap(self):
        a=[{"ramean":359.9998,"decmean":0.,"gmeanpsfmag":19.,"rmeanpsfmag":18.},
           {"ramean":.001,"decmean":0.,"gmeanpsfmag":20.,"rmeanpsfmag":18.}]
        x=catalog_features(a,"ps1",0.,0.)
        self.assertAlmostEqual(x[1],.72,places=4);self.assertAlmostEqual(x[7],1.)
    def sample(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(15,57)).astype(np.float32)
        s=np.array([[0,30],[30,40],[40,49],[49,57]])
        p=np.full((15,5),.2);failed=np.zeros((15,3),bool);y=np.arange(15)%5
        c=ExternalClassifier.fit(x,failed,p,y,np.arange(15),s)
        return x,c,p,failed
    def test_no_evidence_equals_prior(self):
        x,c,p,f=self.sample();q,_=c.predict(x,mask_status(0,f),p)
        np.testing.assert_allclose(q,p,rtol=1e-6)
    def test_hidden_evidence_invariance(self):
        x,c,p,f=self.sample();z=x.copy();z[:,40:]=1e9
        a,_=c.predict(x,mask_status(1,f),p);b,_=c.predict(z,mask_status(1,f),p)
        np.testing.assert_allclose(a,b,rtol=0,atol=0)
    def test_conditional_budget_below_cheapest_action(self):
        states=np.zeros((1,8,6,4),np.float32);losses=np.ones((1,8,6),np.float32)
        m,n=train_conditional(states,losses,[3,2,3],epochs=1)
        self.assertGreater(n,0)
        q=m.predict(np.array([[0.,0.,0.,0.,1/8]],np.float32))
        np.testing.assert_array_equal(q,np.zeros((1,4)))
    def test_callback_budget(self):
        x,c,p,f=self.sample()
        class Prior:
            def predict(self,initial):return np.full((1,5),.2)
        class Policy:
            def predict(self,x):return np.array([[.9,.5,.3,-1]])
        tick=[0.];calls=[]
        def get():
            calls.append("gaia");tick[0]+=3
            return EvidenceResult("ok",np.ones(10))
        m=ExternalAEA(Prior(),c,Policy(),[1,2,3])
        r=m.run(x[0,:30],{"gaia":get,"ps1":lambda: (_ for _ in ()).throw(Exception("must not call"))},5.,clock=lambda:tick[0])
        self.assertEqual(calls,["gaia"]);self.assertEqual(len(r["actions"]),1);self.assertEqual(r["wall_seconds"],3.)
if __name__=="__main__":unittest.main()
