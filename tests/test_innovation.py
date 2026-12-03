import unittest,math
import numpy as np
from astroscout.innovation import contrast,predictive,nightly,diagnostic
from scripts.benchmark_innovation import find_anchor
from scripts.benchmark_evidence_revision import fixture,NOW
from astroscout.scientific_assessment import assess
class InnovationTests(unittest.TestCase):
    def test_positive_innovation_and_stable(self):
        prior=[(i*5.,0.,1.) for i in range(8)]
        a=contrast(prior,(40.,20.,1.),threshold=5.)
        b=contrast(prior,(40.,0.,1.))
        self.assertGreater(a["log_predictive_ratio"],0)
        self.assertLess(b["log_predictive_ratio"],0)
        self.assertLess(a["trigger_conditioned_ratio"],a["log_predictive_ratio"])
    def test_scale_and_offset_invariance(self):
        prior=[(i*5.,math.sin(i),1.) for i in range(8)]
        a=contrast(prior,(40.,20.,1.))
        b=contrast([(t,7*y+123,7*e) for t,y,e in prior],(40.,263.,7.))
        self.assertAlmostEqual(a["log_predictive_ratio"],b["log_predictive_ratio"],places=8)
    def test_causal_anchor_no_future_leakage(self):
        p=[(2459000.+5*i+.2,0.,1.) for i in range(8)]
        anchor=(2459041.1,10.,1.)
        a=find_anchor({"r":p+[anchor]})
        b=find_anchor({"r":p+[anchor,(2459041.3,900.,.01),(2459043.,400.,1.)]})
        self.assertEqual(a,b)
        self.assertEqual(a[0],anchor)
        with self.assertRaises(ValueError):predictive(p+[anchor],anchor[0],anchor[2])
    def test_conditioning_matches_density_normalization(self):
        prior=[(i*5.,0.,1.) for i in range(8)]
        for flag in (True,False):
            a=contrast(prior,(40.,8.,1.),threshold=5.,correlated=flag)
            b=contrast(prior,(40.,20.,1.),threshold=5.,correlated=flag)
            self.assertAlmostEqual(a["trigger_conditioned_ratio"]-a["log_predictive_ratio"],b["trigger_conditioned_ratio"]-b["log_predictive_ratio"])
    def test_diagnostic_does_not_change_gate(self):
        row,s,r,v=fixture()
        a=assess(row,s,r,v,now=NOW)
        self.assertEqual(a["predictive_innovation"]["state"],"unavailable")
        from astroscout.candidate_review import decide
        self.assertTrue(decide(row,s,a,now=NOW)["report_allowed"])
        self.assertEqual(diagnostic(row,s,{})["state"],"unavailable")
    def test_kalman_matches_dense_gaussian_conditionals(self):
        # Compare every grid component to dense differenced covariance.
        from astroscout.innovation import TAUS,AMPLITUDES
        from scipy.special import logsumexp
        p=[(i*5.+.3*math.sin(i),math.sin(i)*3.+1.,.7+.1*i) for i in range(9)]
        t=50.;err=1.5
        scale,mu,var,w=predictive(p,t,err)
        grid=[(30.,0.,j) for j in (0.,1.,4.,16.)]+[(tau,a,j) for tau in TAUS for a in AMPLITUDES for j in (0.,1.)]
        x=np.asarray(p);times=np.r_[x[:,0],t];es=np.r_[x[:,2],err]/scale
        d=x[1:,1]/scale-x[0,1]/scale
        # Differences from first observation integrate out the constant offset.
        n=len(times);D=np.eye(n)[1:]-np.eye(n)[0]
        refs=[]
        for tau,amp,j in grid:
            K=amp**2*np.exp(-abs(times[:,None]-times[None,:])/tau)+np.diag(es**2+j**2)
            C=D@K@D.T;P=C[:-1,:-1];c=C[-1,:-1]
            solve=np.linalg.solve(P,d)
            refs.append((x[0,1]/scale+c@solve,C[-1,-1]-c@np.linalg.solve(P,c),-.5*(np.linalg.slogdet(P)[1]+d@solve)))
        ref=np.asarray(refs)
        np.testing.assert_allclose(mu,ref[:,0],rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(var,ref[:,1],rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(w,ref[:,2]-logsumexp(ref[:,2]),rtol=1e-7,atol=1e-7)
    def test_measurement_selection(self):
        self.assertEqual(nightly([(1.1,2,3),(1.2,4,1),(2.3,-5,2)]),[(1.2,4.,1.),(2.3,-5.,2.)])
class SequentialEvidenceTests(unittest.TestCase):
    def test_sequential_consumes_only_until_first_decision(self):
        from scripts.benchmark_sequential_innovation import decisions,metrics
        probs=np.array([[.99,.5,.2,.1],[.6,.5,.1,.9],[.5,.6,.7,.5]])
        costs=np.array([[6,12,24,64],[6,12,18,18],[6,9,9,9]])
        d,c=decisions(probs,costs,"sequential",.35)
        np.testing.assert_array_equal(d,[1,0,-1])
        np.testing.assert_array_equal(c,[6,18,9])
        m=metrics(np.array([1,1,0]),d,c)
        self.assertAlmostEqual(m["coverage"],2/3)
        self.assertAlmostEqual(m["selective_error"],.5)
        self.assertEqual(m["by_true_class"]["1"]["wrong"],1)
    def test_calibration_refuses_unsafe_and_small_sample(self):
        from scripts.benchmark_sequential_innovation import calibrate,cp_upper
        y=np.r_[np.zeros(10),np.ones(10)]
        p=np.full((20,4),.5);c=np.tile([6,12,24,64],(20,1))
        self.assertIsNone(calibrate(y,p,c,"sequential",280))
        self.assertGreater(cp_upper(0,10,.05/280),.1)
        self.assertLess(cp_upper(0,300,.05/280),.1)
if __name__=="__main__":unittest.main()
