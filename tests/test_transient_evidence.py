import unittest
import numpy as np
from astroscout.transient_evidence import fit_stamp, forced_history, combine_image_evidence
class EvidenceTest(unittest.TestCase):
    def test_point_and_impulse(self):
        y,x=np.indices((31,31));p=np.exp(-((x-15)**2+(y-15)**2)/4)
        r=fit_stamp(100*p,np.ones_like(p),p,(15,15))
        self.assertEqual(r["status"],"point_source_supported")
        a=np.zeros_like(p);a[15,15]=100
        self.assertEqual(fit_stamp(a,np.ones_like(a),p,(15,15))["status"],"ambiguous")
    def test_negative(self):
        y,x=np.indices((31,31));p=np.exp(-((x-15)**2+(y-15)**2)/4)
        self.assertEqual(fit_stamp(-100*p,np.ones_like(p),p,(15,15))["status"],"ambiguous")
    def test_missing_history(self):
        self.assertEqual(forced_history([],100)["status"],"no_pre_discovery_coverage")
    def test_history(self):
        r={"r:diaForcedSourceId":"1","r:midpointMjdTai":90,"r:psfFlux":0,"r:psfFluxErr":10,"r:band":"g"}
        a=forced_history([r,r],100)
        self.assertEqual(a["pre_first_rows"],1)
        self.assertEqual(len(a["nondetection_limits"]),1)
    def test_visits(self):
        x={"status":"point_source_supported","visit":1,"night":1}
        self.assertEqual(combine_image_evidence([x,x])["independent_visits"],1)
if __name__=="__main__":unittest.main()

