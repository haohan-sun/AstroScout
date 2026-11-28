import unittest
from datetime import datetime,timezone
import numpy as np
from scripts.prepare_aea_real import extract,temporal_qa,quality
from scripts.train_aea_real import allowed,qtargets,splits
from scripts.collect_aea_real import class_name
from astroscout.aea_providers import parse_response
def row(t,band=1,mag=18,tag="valid"):
    return {"i:jd":t+2400000.5,"i:fid":band,"i:magpsf":mag,"i:sigmapsf":.05,"i:drb":.99,"i:isdiffpos":"t","d:tag":tag,"i:diffmaglim":20.5}
class RealAEATest(unittest.TestCase):
    def test_class(self):
        self.assertEqual(class_name("SN IIb"),"SN_Ibc")
        self.assertEqual(class_name("SN Ia-91T"),"SN_Ia")
        self.assertEqual(class_name("TDE-He"),"TDE")
        self.assertIsNone(class_name("nova"))
    def test_upper_limit_not_detection(self):
        self.assertFalse(quality(row(60000,tag="upperlim")))
        self.assertIsNone(extract([row(60000,tag="upperlim")]))
    def test_time_censor(self):
        r=[row(60000),row(60002,2),row(60007,3),row(60031)]
        x,s,_,_=extract(r)
        r[-1]["i:magpsf"]=10
        v,_,_,_=extract(r);np.testing.assert_array_equal(x,v)
        r[-2]["i:magpsf"]=10
        v,_,_,_=extract(r);np.testing.assert_array_equal(x[:s[3][1]],v[:s[3][1]])
    def test_day3_action_never_future(self):
        self.assertNotIn(3,allowed(0,8,3))
        q=qtargets(np.ones((8,2)),5,3)
        self.assertTrue(np.isnan(q[:,:,:,3]).all())
    def test_temporal_boundary(self):
        def mjd(s):return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()/86400+40587
        self.assertEqual(temporal_qa(mjd("2025-08-01"),2023),"trigger_year_mismatch")
        self.assertEqual(temporal_qa(mjd("2022-12-15"),2022),"crosses_observation_split_boundary")
        self.assertIsNone(temporal_qa(mjd("2022-11-01"),2022))
    def test_empty_vs_invalid(self):
        good=b'<VOTABLE><RESOURCE><INFO name="QUERY_STATUS" value="OK"/><TABLE><FIELD name="source_id"/><FIELD name="ra"/><FIELD name="dec"/><DATA><TABLEDATA/></DATA></TABLE></RESOURCE></VOTABLE>'
        self.assertEqual(parse_response("gaia",good)["status"],"no_match")
        with self.assertRaises(ValueError):parse_response("gaia",good.replace(b'value="OK"',b'value="ERROR"'))
        with self.assertRaises(ValueError):parse_response("ps1",b"HTTP error\n")
        self.assertEqual(parse_response("ps1",b"objID,raMean,decMean\n")["status"],"no_match")
if __name__=="__main__":unittest.main()
