import unittest
import numpy as np
from astroscout.ztf_priority import extract,FEATURES,BrightPriority,review_with_priority,known_sso
from astroscout.ztf_stamp import normalize_stamp,inspect_difference

def row(t,mag=19.,band=1,**kw):
    return {"jd":t,"fid":band,"magpsf":mag,"sigmapsf":.08,"drb":.99,"rb":.9,"isdiffpos":"t","candid":str(t)+str(band),"diffmaglim":20.,**kw}
class TestZTFPriority(unittest.TestCase):
    def test_causal_future_invariance(self):
        a=[row(2460000.),row(2460001.,18.5),row(2460004.,13.)]
        np.testing.assert_allclose(extract(a,2460003.,3),extract(a[:2],2460003.,3),equal_nan=True)
        self.assertIsNone(extract(a,2460002.,3))
    def test_first_alert_invariance_and_dedup(self):
        a=[row(2460000.),row(2460001.,18.)]
        np.testing.assert_allclose(extract(a,2460000.,0),extract(a[:1],2460000.,0),equal_nan=True)
        np.testing.assert_allclose(extract(a+a,2460003.,3),extract(a,2460003.,3),equal_nan=True)
    def test_known_sso_gate(self):
        self.assertFalse(known_sso(row(2460000.,ssnamenr="-999")))
        self.assertTrue(known_sso(row(2460000.,ssnamenr="34348")))
        self.assertIsNone(extract([row(2460000.,ssnamenr="34348")],2460000.,0))
        v=review_with_priority([row(2460000.,ssnamenr="34348")],cutoff_jd=2460000.)
        self.assertEqual(v["bright_model_state"],"gated")
    def test_model_preserves_disposition(self):
        m=BrightPriority({"schema":"astroscout-bright-priority-v1","features":list(FEATURES),"horizon":0,"kind":"logistic","median":[0]*len(FEATURES),"scale":[1]*len(FEATURES),"coef":[0]*(2*len(FEATURES)),"intercept":2.})
        a=[row(2460000.)];v=review_with_priority(a,model=m,cutoff_jd=2460000.)
        self.assertGreater(v["bright_peak_score"],.5)
        for c in [{"stellar_confirmed":True},{"official_tns":"match"}]:
            v=review_with_priority(a,context=c,model=m,cutoff_jd=2460000.)
            self.assertIsNone(v["bright_peak_score"])
    def test_normalize_invalid_and_large(self):
        for x in [np.zeros((63,63)),np.full((63,63),np.nan),np.ones((10,10))]:
            with self.assertRaises(ValueError):normalize_stamp(x)
        x=normalize_stamp(np.full((63,63),1e300));self.assertAlmostEqual(float(np.linalg.norm(x)),1.,places=5)
    def test_psf_discriminates_impulse_dipole(self):
        rng=np.random.default_rng(391);y,x=np.indices((63,63));x=x-31;y=y-31
        g=np.exp(-(x*x+y*y)/(2*(2.5/2.35482)**2));noise=rng.normal(size=x.shape)
        good=inspect_difference(noise+30*g);self.assertEqual(good["status"],"point_source_supported")
        impulse=noise.copy();impulse[31,31]+=100
        self.assertEqual(inspect_difference(impulse)["status"],"ambiguous")
        self.assertEqual(inspect_difference(noise+45*g*x)["status"],"ambiguous")
if __name__=="__main__":unittest.main()
