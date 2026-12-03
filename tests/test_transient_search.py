import unittest
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from astroscout.transient_search import start_time, evolution, duplicate_state, rank_candidate
from scripts.live_transient_v2 import store_rubin_history

def row(i,night,t,band,f,e=10):
    return {"r:diaSourceId":str(i),"r:visit":night*100000+1,"r:midpointMjdTai":t,
            "r:band":band,"r:psfFlux":f,"r:psfFluxErr":e,"r:snr":f/e,"r:reliability":.99}

class TransientSearchTest(unittest.TestCase):
    def test_window(self):
        self.assertEqual(start_time(datetime(2026,12,1,1,tzinfo=timezone.utc),12),"2026-11-30 13:00:00")
    def test_same_band_only(self):
        self.assertIsNone(evolution([row(1,1,1,"g",100),row(2,2,2,"r",1000)])["best_rise"])
    def test_rise_dedup(self):
        a=row(1,1,1,"g",100)
        ev=evolution([a,a,row(2,2,2,"g",400)])
        self.assertEqual(ev["nightly"][0]["n"],1)
        self.assertAlmostEqual(ev["best_rise"]["delta_mag"],1.50515,places=4)
        self.assertGreater(ev["rise_bonus"],0)
    def test_fade_not_rejected(self):
        ev=evolution([row(1,1,1,"r",400),row(2,2,2,"r",100)])
        self.assertEqual(ev["rise_bonus"],0)
    def test_flags(self):
        a=row(1,1,1,"g",100);a["r:isDipole"]=True
        self.assertEqual(evolution([a])["nightly"],[])
    def test_withdrawal_overrides_older_active_copy_in_either_order(self):
        active=row(1,1,1,"g",100)
        withdrawal={**active,"r:timeWithdrawnMjdTai":61377.1}
        for records in ([active,withdrawal],[withdrawal,active],[withdrawal]):
            self.assertEqual(evolution(records)["nightly"],[])

    def test_last_detection_withdrawal_is_persisted_and_cannot_reappear(self):
        now=datetime(2026,12,3,tzinfo=timezone.utc)
        active={**row(1,1,61377.0,"g",100),"r:diaObjectId":"12"}
        with TemporaryDirectory() as directory:
            base=Path(directory)
            store_rubin_history(base,"12",[active],{},now)
            path=base/"updates"/"latest_rubin.json"
            self.assertEqual(json.loads(path.read_text())["review"]["quality_detections"],1)
            withdrawal={**active,"r:timeWithdrawnMjdTai":61377.1}
            store_rubin_history(base,"12",[withdrawal],{},now)
            later=store_rubin_history(base,"12",[active],{},now)
            self.assertEqual(later,[withdrawal])
            self.assertEqual(json.loads(path.read_text())["review"]["quality_detections"],0)

    def test_duplicate_status(self):
        self.assertEqual(duplicate_state(),"unverified")
        self.assertEqual(duplicate_state(mirror="no_match"),"mirror_no_match_only")
        self.assertEqual(duplicate_state(official="no_match"),"official_no_public_match")
        self.assertEqual(duplicate_state(mirror="match",official="no_match"),"known_match")
    def test_external_label_advisory(self):
        c={"oid":"123","score":5,"raw":[row(1,1,1,"g",100)]}
        r=rank_candidate(c,{"class_label":"Periodic","lookup_ok":True})
        self.assertIn("review_historical_variability",r["notes"])
        self.assertEqual(r["priority"],5)
        self.assertEqual(r["duplicate_state"],"mirror_no_match_only")

if __name__=="__main__": unittest.main()
