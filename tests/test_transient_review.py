import unittest
from astroscout.transient_review import review_rubin, review_ztf, sort_key, current_official_state
from datetime import datetime, timezone

def row(i,night,t,f,**kwargs):
    return {"r:diaSourceId":str(i),"r:visit":night*100000+1,
            "r:midpointMjdTai":t,"r:band":"g","r:psfFlux":f,
            "r:psfFluxErr":10,"r:snr":f/10,"r:reliability":.99,
            "r:ra":8.,"r:dec":-43.,**kwargs}
def zrow(i,fid=1,**kwargs):
    return {"candid":str(i),"fid":fid,"pid":i,"isdiffpos":1,"drb":.99,
            "magpsf":18.,"sigmapsf":.06,"magpsf_corr":17.63,"sigmapsf_corr":.043,**kwargs}
class ReviewTest(unittest.TestCase):
    def test_long_history_and_fade(self):
        a=review_rubin([row(1,1,100,400),row(2,20,119,100)])
        self.assertTrue(a["recovery_queue"])
        self.assertLess(a["strongest_evolution"]["delta_mag"],0)
        self.assertEqual(a["disposition"],"review")
    def test_no_penalty_nuclear(self):
        rows=[row(1,1,100,100),row(2,2,101,300)]
        a=review_rubin(rows);b=review_rubin(rows,{"counterpart_type":"SER","counterpart_sep_arcsec":.1})
        self.assertEqual(b["route"],"nuclear_transient")
        self.assertEqual(a["review_priority"],b["review_priority"])
    def test_psf_not_confirmed_star(self):
        self.assertEqual(review_rubin([row(1,1,100,100)],{"counterpart_type":"PSF","counterpart_sep_arcsec":.07})["route"],"unresolved_counterpart")
    def test_known_and_moving(self):
        a=review_rubin([row(1,1,100,100,**{"f:xm_tns_fullname":"AT 2026abc"})])
        self.assertEqual(a["disposition"],"known_report")
        b=review_rubin([row(2,1,100,100,**{"r:ssObjectId":123})])
        self.assertEqual(b["quality_detections"],0)
    def test_exact_id_and_visits(self):
        a=row(1,1,100,100);b=row(2,1,100,100)
        r=review_rubin([a,a,b])
        self.assertEqual(r["quality_detections"],2)
        self.assertEqual(r["independent_visits"],1)
    def test_no_assumption_on_history(self):
        a=review_rubin([row(1,1,100,100)])
        self.assertIn("historical_coverage_incomplete",a["review_notes"])
        self.assertEqual(a["duplicate_state"],"unverified")
    def test_official_expiry(self):
        now=datetime(2026,11,28,18,tzinfo=timezone.utc)
        self.assertIsNone(current_official_state({"official_tns":"no_match","official_tns_checked_utc":"2026-11-28T08:00:00Z"},now))
        self.assertEqual(current_official_state({"official_tns":"no_match","official_tns_checked_utc":"2026-11-28T17:00:00Z"},now),"no_match")
        self.assertEqual(current_official_state({"official_tns":"match"},now),"match")
    def test_ztf_baseline(self):
        r=review_ztf([zrow(1),zrow(2,3)],{"g":{"n":459,"median":18.791,"scatter_mad":.064}},{"stellar_confirmed":True})
        self.assertTrue(r["strong_baseline_anomaly"])
        self.assertAlmostEqual(r["baseline_changes"][0]["flux_ratio"],2.91,places=2)
        self.assertFalse(r["same_band_followup"])
        self.assertEqual(r["route"],"stellar_activity")
    def test_ztf_known_sso(self):
        r=review_ztf([zrow(1,ssnamenr="874")])
        self.assertEqual(r["quality_detections"],0)
    def test_ztf_unknown_baseline(self):
        r=review_ztf([zrow(1)])
        self.assertFalse(r["strong_baseline_anomaly"])
        self.assertIn("historical_baseline_missing",r["review_notes"])
    def test_ztf_repeated_same_exposure(self):
        r=review_ztf([zrow(1,pid=7),zrow(2,pid=7)])
        self.assertFalse(r["same_band_followup"])
if __name__=="__main__":unittest.main()
