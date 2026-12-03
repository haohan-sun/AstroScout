import unittest
from itertools import product
from astroscout.targeted_audit import TargetedAudit
class TargetedTests(unittest.TestCase):
    def test_complete_and_missing(self):
        rows=[{"id":str(i),"decisions":{"a":int(i<3),"b":int(i%2==0)}} for i in range(6)]
        a=TargetedAudit(rows,["a","b"],7)
        while ids:=a.next_batch(6-len(a.labels)):
            a.submit({i:None if i=="0" else int(int(i)%2==0) for i in ids})
        self.assertEqual(len(a.labels),6)
        for v in (0,1):
            for p,r in a.risk().items():
                pred=[i for i in a.rows if a.rows[i][a.policies.index(p)]==1]
                y=lambda i:v if i=="0" else a.labels[i]
                self.assertGreaterEqual(r["false_clearance_upper"],sum(y(i)==0 for i in pred)/len(pred))
    def test_never_reuse_outside_prefix(self):
        rows=[{"id":str(i),"decisions":{"a":1}} for i in range(20)]
        a=TargetedAudit(rows,["a"],1)
        self.assertEqual(a.next_batch(7),[])
        ids=a.next_batch(8);self.assertEqual(len(ids),8)
        with self.assertRaises(ValueError):a.submit({ids[0]:1})
        a.submit({i:1 for i in ids})
        self.assertEqual(a.risk()["a"]["false_clearance_upper_sampled"],8)
        self.assertIsNone(a.risk()["a"]["nonadmitted_positive_upper"])
if __name__=="__main__":unittest.main()
