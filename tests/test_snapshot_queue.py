import unittest
from astroscout.snapshot_queue import eligible,score,review_queue
def row(oid,**kw):
    r={"survey":"ztf","object_id":oid,"first_mjd":60000.,"last_mjd":60001.,"last_mag":18.,"n_nights":2,"n_sources":2,"reliability_max":.99,"is_sso":False,"tns_name":None}
    r.update(kw);return r
class SnapshotQueueTest(unittest.TestCase):
    def test_known_and_future_excluded(self):
        a=[row("a",is_sso=True),row("b",tns_name="AT2026a"),row("c",last_mjd=60003.),row("d")]
        self.assertEqual([r["object_id"] for r in review_queue(a,60002.,10,set())],["d"])
    def test_budget_and_dedup(self):
        a=[row("a"),row("a",last_mjd=60002.),row("b"),row("c")]
        q=review_queue(a,60002.,2,set())
        self.assertEqual(len(q),2);self.assertEqual(len({r["object_id"] for r in q}),2)
        self.assertEqual(review_queue(a,60002.,10,{("ztf","a"),("ztf","b")})[0]["object_id"],"c")
    def test_multinight_and_missing(self):
        self.assertGreater(score(row("a",trend_14d=-.5)),score(row("a",trend_14d=.5)))
        self.assertGreater(score(row("a",n_nights=3)),score(row("a",n_nights=1)))
        self.assertTrue(eligible(row("a",reliability_max=None),60002.))
        self.assertEqual(score(row("a",n_nights=1,trend_14d=-99)),score(row("a",n_nights=1,trend_14d=None)))
    def test_zero_budget(self):
        self.assertEqual(review_queue([row("a")],60002.,0,set()),[])
if __name__=="__main__":unittest.main()
