import unittest
from unittest.mock import patch
from astroscout.data import scientific_lookup as q

FORM='<input name="ra" value="10.0"><input name="decl" value="-20.0"><input name="radius" value="10"><select name="coords_unit"><option value="arcsec" selected>arcsec</option></select>'
EMPTY=FORM+"<p>No results found</p>"
MATCH=FORM+'<table><tr><th>Name</th><th>RA</th><th>DEC</th></tr><tr><td><a href="/object/2026example">AT 2026example</a></td><td>10.00001</td><td>-20.0</td></tr></table>'

class Response:
    def __init__(self,text,status=200):
        self.text=text
        self.content=text.encode()
        self.status_code=status
        self.url=q.TNS_WEB
class Session:
    def __init__(self,response):self.response=response
    def get(self,*args,**kw):return self.response

class LookupTest(unittest.TestCase):
    def test_no_key_web_fallback(self):
        result=q.tns_lookup(10,-20,session=Session(Response(EMPTY)),api=lambda *a:{"state":"not_configured"},snapshot=lambda *a:{"state":"unavailable"})
        self.assertEqual(result["state"],"no_match")
        self.assertEqual(result["authority"],"official_public_web")
    def test_verified_nearby(self):
        state,rows=q.parse_tns_page(MATCH,10,-20,10)
        self.assertEqual(state,"match")
        self.assertLess(rows[0]["separation_arcsec"],1)
    def test_blank_and_wrong_cone_rejected(self):
        for html in ("<p>No results found</p>",EMPTY.replace('value="10.0"','value="11.0"'),EMPTY.replace('selected','')):
            with self.assertRaises(ValueError):q.parse_tns_page(html,10,-20,10)
    def test_mirror_not_official(self):
        result=q.tns_lookup(10,-20,mirror_state="mirror_no_match_only",session=Session(Response("",403)),api=lambda *a:{"state":"not_configured"},snapshot=lambda *a:{"state":"unavailable"})
        self.assertEqual(result["state"],"mirror_no_match_only")
        self.assertEqual(result["authority"],"mirror_only")
    def test_conflicting_positive_mirror(self):
        for api in (lambda *a:{"state":"no_match"},lambda *a:{"state":"not_configured"}):
            result=q.tns_lookup(10,-20,mirror_state="match",session=Session(Response(EMPTY)),api=api)
            self.assertEqual(result["state"],"mirror_match")
            self.assertEqual(result["authority"],"conflicting_evidence")
    def test_match_wrong_units_rejected(self):
        with self.assertRaises(ValueError):q.parse_tns_page(MATCH.replace('value="arcsec"','value="deg"'),10,-20,10)
    def test_rate_limit_no_web(self):
        with patch.object(q,"tns_web",side_effect=AssertionError):
            self.assertEqual(q.tns_lookup(10,-20,api=lambda *a:{"state":"rate_limited"})["state"],"unverified")
    def test_tap_failure(self):
        self.assertEqual(q.tap(q.GAIA,"select 1","gaia",session=Session(Response("<html/>")))["state"],"unavailable")
    def test_skybot_http_204(self):
        result=q.skybot(10,-20,2460085.5,"I41",session=Session(Response("",204)))
        self.assertEqual(result["state"],"no_match")
    def test_southern_coverage(self):
        self.assertEqual(q.panstarrs(10,-45,5)["state"],"outside_nominal_coverage")
    def test_staged_match_preferred(self):
        with patch.object(q,"tns_web",side_effect=AssertionError):
            result=q.tns_lookup(10,-20,api=lambda *a:{"state":"not_configured"},
                               snapshot=lambda *a:{"state":"match"})
        self.assertEqual(result["authority"],"official_staged_csv")
    def test_staged_negative_not_realtime(self):
        result=q.tns_lookup(10,-20,session=Session(Response("",403)),api=lambda *a:{"state":"not_configured"},
             snapshot=lambda *a:{"state":"snapshot_no_match_only","coverage_through_utc":"2026-11-29T06:00:00+00:00"})
        self.assertEqual(result["state"],"snapshot_no_match_only")
        self.assertEqual(result["coverage_through_utc"],"2026-11-29T06:00:00+00:00")
    def test_api_preferred(self):
        with patch.object(q,"tns_web",side_effect=AssertionError):
            self.assertEqual(q.tns_lookup(10,-20,api=lambda *a:{"state":"match"})["authority"],"official_api")
if __name__=="__main__":unittest.main()
