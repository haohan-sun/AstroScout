import unittest
import numpy as np
from astroscout.discovery_rank import trajectory_features,FEATURES,WINDOWS,empirical_tail,TrajectoryRisk,ConditionalTrajectoryRisk,DiscoveryReviewModel,native_boost

def row(t,mag=19.,band=1,positive=True,**kw):
    return {"jd":t,"fid":band,"magpsf":mag,"sigmapsf":.08,"drb":.99,"isdiffpos":"t" if positive else "f","candid":str(t)+str(band),"diffmaglim":20.5,**kw}
class DiscoveryTest(unittest.TestCase):
    def test_causal_cutoff_and_duplicate(self):
        a=[row(2459000),row(2459001,18.6),row(2459002,17.5),row(2459004,15)]
        x=trajectory_features(a,2459000,2459003)
        np.testing.assert_allclose(x,trajectory_features(a[:3]*2,2459000,2459003),equal_nan=True)
        self.assertEqual(x.shape,(len(FEATURES),))
    def test_negative_history_not_positive(self):
        a=[row(2458999,19,positive=False),row(2459000,18)]
        x=trajectory_features(a,2459000,2459000)
        self.assertEqual(x[FEATURES.index("pre_positive")],0.)
        self.assertAlmostEqual(x[FEATURES.index("pre_negative")],np.log(2))
    def test_upper_limits_never_detections(self):
        a=[{"jd":2458999,"fid":1,"d:tag":"upperlim","diffmaglim":20.7},row(2459000)]
        x=trajectory_features(a,2459000,2459000)
        self.assertAlmostEqual(x[FEATURES.index("g_latest_limit")],20.7)
        self.assertEqual(x[FEATURES.index("g_pre_n")],0)
    def test_empirical_ties(self):
        np.testing.assert_allclose(empirical_tail([1,2,2,3],[0,2,4]),[1,.8,.2])
    def test_object_level_prefix(self):
        rng=np.random.default_rng(2);ref=rng.normal(size=(80,5));cal=rng.normal(size=(80,5))
        q=TrajectoryRisk.fit(ref,cal);x=rng.normal(size=(10,5))
        z,p=q.evaluate(x)
        self.assertTrue((np.diff(p,axis=1)<=0).all())
        np.testing.assert_allclose(q.evaluate(x[:,:3])[1],p[:,:3])
    def test_conditional_monotonic_and_nonsaturating(self):
        rng=np.random.default_rng(391);ref=rng.normal(size=(100,5));cal=rng.normal(size=(100,5));mag=np.r_[np.full(50,18.),np.full(50,20.)]
        q=ConditionalTrajectoryRisk.fit(ref,mag,cal,mag)
        raw=np.array([[50.,60.,70.,80.,90.],[100.,110.,120.,130.,140.]])
        z,p,r=q.evaluate(raw,[18.,18.])
        self.assertGreater(z[1,-1],z[0,-1]);self.assertTrue((np.diff(p,axis=1)<=0).all())
        np.testing.assert_allclose(q.evaluate(raw[:,:2],[18.,18.])[1],p[:,:2])
        self.assertTrue((p>=1/51).all())
        q2=ConditionalTrajectoryRisk.from_dict(q.to_dict());np.testing.assert_allclose(q2.evaluate(raw,[18.,18.])[1],p)
    def test_review_gate(self):
        rng=np.random.default_rng(1);q=ConditionalTrajectoryRisk.fit(rng.normal(size=(100,5)),np.r_[np.zeros(50),np.ones(50)],rng.normal(size=(100,5)),np.r_[np.zeros(50),np.ones(50)])
        m=DiscoveryReviewModel({"schema":"astroscout-discovery-v5.1","features":list(FEATURES),"windows":list(WINDOWS),"risk":q.to_dict()})
        self.assertEqual(m.review([],1.,2.,{"official_tns":"match"})["state"],"known_report")
        self.assertEqual(m.review([],1.,2.)["state"],"incomplete_history")
        self.assertEqual(m.review([row(2459000,ssnamenr="123")],2459000,2459000,{"history_complete":True})["state"],"moving_object")
if __name__=="__main__":unittest.main()
