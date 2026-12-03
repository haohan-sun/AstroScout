import unittest,copy
from astroscout.early_evidence import score,diagnostic
from astroscout.scientific_assessment import assess
from scripts.benchmark_evidence_revision import fixture,NOW

class EarlyEvidenceTests(unittest.TestCase):
    def test_signed_and_censored(self):
        self.assertGreater(score(100,5,[(0,5,False)])["log_likelihood_ratio"],0)
        self.assertLess(score(100,5,[(100,5,False)])["log_likelihood_ratio"],0)
        self.assertGreater(score(100,5,[(25,5,True)])["log_likelihood_ratio"],0)
        self.assertLess(abs(score(100,5,[(500,100,True)])["log_likelihood_ratio"]),.01)
        self.assertIsNone(score(100,5,[]))
    def test_faint_persistent_alternative(self):
        result=score(100,5,[(20,4,False)]*3)
        self.assertGreater(result["log_likelihood_ratio"],0)
        self.assertLess(result["alternative_contrasts"]["0.2"],0)
    def test_duplicate_and_missing(self):
        row,s,r,v=fixture()
        a=diagnostic(row,s,r)
        self.assertEqual(a["state"],"diagnostic")
        self.assertGreater(a["log_likelihood_ratio"],0)
        r["history"]["response"].append(copy.deepcopy(r["history"]["response"][0]))
        self.assertEqual(a,diagnostic(row,s,r))
        self.assertEqual(diagnostic(row,s,{"sync":r["sync"]})["state"],"unavailable")
        self.assertEqual(diagnostic(row,s,{})["state"],"unavailable")
    def test_admissible_only(self):
        row,s,r,v=fixture()
        r["history"]["response"].append(dict(r["history"]["response"][0],**{"r:psfFlux":900.}))
        a=assess(row,s,r,v,now=NOW)
        self.assertEqual(a["early_evidence"]["state"],"unavailable")
    def test_ztf_anchor_binding(self):
        from astroscout.candidate_review import digest
        row={"survey":"ztf","object_id":"ZTF18abcdefg"}
        r={"candid":"123","mjd":60000.7,"fid":1,"magpsf":18.,"sigmapsf":.05,"drb":.99,"isdiffpos":"1"}
        s={"rows":[r]}
        f={"source_id":"123","row_digest":digest(r),"packet_identity_verified":True,"packet_sha256":"a"*64,
           "previous_limits":[{"pid":"888","jd":2460000.1,"limiting_ab":21.,"fid":1}]}
        # anchor JD 2460001.2, earlier distinct bin
        c={"sync":{"state":"complete"},"image":{"response":[f]}}
        a=diagnostic(row,s,c)
        self.assertEqual(a["state"],"diagnostic")
        self.assertGreater(a["log_likelihood_ratio"],0)
        f["row_digest"]="bad"
        self.assertEqual(diagnostic(row,s,c)["state"],"unavailable")
if __name__=="__main__":unittest.main()
