import unittest
from datetime import datetime,timedelta,timezone
from astroscout.evidence_scheduler import plan,source_version,update_state

T=datetime(2026,1,1,tzinfo=timezone.utc)
def job(oid,v="v1",state=None,priority=1):
    return {"oid":oid,"version":v,"state":state or {},"priority":priority}
def ok():
    return {"official_tns":{"state":"no_match","authority":"official_public_web"},
            "catalog_evidence":{"gaia":[{"state":"no_match"}]}}
class SchedulerTest(unittest.TestCase):
    def test_source_version_exact(self):
        self.assertEqual(source_version([123456789012345678,"123456789012345679",123456789012345678]),
                         source_version(["123456789012345679","123456789012345678"]))
        with self.assertRaises(ValueError):source_version([1.0])
    def test_changed_beats_fresh(self):
        state=update_state({},ok(),"v1",T)
        selected=plan([job("a",state=state),job("b","v2",state)],1,T+timedelta(hours=2))
        self.assertEqual(selected["selected"][0]["oid"],"b")
        self.assertEqual(selected["selected"][0]["reason"],"new_observation")
    def test_reserved_overdue_slot_beats_high_priority(self):
        old=update_state({},ok(),"v1",T)
        young=update_state({},ok(),"v1",T+timedelta(hours=28))
        selected=plan([job("a",state=old),job("b","v2",young,100)],2,T+timedelta(hours=30))
        self.assertEqual(selected["selected"][0]["oid"],"a")
        self.assertEqual(selected["selected"][0]["reason"],"fairness_overdue")
    def test_failure_preserves_verified_and_backoff(self):
        old=update_state({},ok(),"v1",T)
        fail=update_state(old,{"official_tns":{"state":"unverified"},
            "catalog_evidence":{"gaia":[{"state":"unavailable"}]}},"v2",T+timedelta(hours=2))
        self.assertEqual(fail["last_verified"],old["last_verified"])
        self.assertEqual(fail["last_fully_verified_version"],"v1")
        self.assertEqual(fail["latest_outcomes"]["tns"],"unresolved")
        self.assertEqual(plan([job("a","v3",fail)],1,T+timedelta(hours=3))["selected"],[])
        self.assertEqual(len(plan([job("a","v3",fail)],1,T+timedelta(hours=4))["selected"]),1)
    def test_negative_mirror_not_verified(self):
        for state in ("mirror_no_match_only","snapshot_no_match_only","mirror_match"):
            r=update_state({},{"official_tns":{"state":state,"authority":"mirror_only"}},"v1",T)
            self.assertNotIn("tns",r["last_verified"])
            self.assertEqual(r["consecutive_unresolved"],1)
    def test_verified_reset_and_southern_coverage(self):
        old=update_state({},{"official_tns":{"state":"unverified"}},"v1",T)
        result=ok()
        result["catalog_evidence"]["ps1"]=[{"state":"outside_nominal_coverage"}]
        new=update_state(old,result,"v2",T+timedelta(hours=2))
        self.assertEqual(new["consecutive_unresolved"],0)
        self.assertIsNone(new["retry_after_utc"])
        self.assertEqual(new["latest_outcomes"]["catalog:ps1"],"outside_coverage")
    def test_budget_and_unique_ids(self):
        jobs=[job(str(i)) for i in range(6)]
        self.assertEqual(len(plan(jobs,2,T)["selected"]),2)
        self.assertEqual(plan(jobs,0,T)["deferred"],6)
        with self.assertRaises(ValueError):plan([job("a"),job("a")],1,T)
if __name__=="__main__":unittest.main()
