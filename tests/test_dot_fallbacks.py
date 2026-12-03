import io,json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from astroscout import ztf_original as z
from astroscout.data import scientific_lookup as q
from astroscout import milliquas as m
from astroscout.bot_runtime import xmo_review
from astroscout.production_live import ProductionLive
from astropy.table import Table
from astropy.io.votable import from_table,writeto
from astropy.io.votable.tree import Info

class Response:
    def __init__(self,raw,status=200,ctype="application/octet-stream"):
        self.content=raw;self.status_code=status;self.headers={"Content-Type":ctype}
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def iter_content(self,*a):yield self.content

class Session:
    def __init__(self,r):self.r=r;self.calls=[]
    def get(self,url,**kw):self.calls.append((url,kw));return self.r

def votable(names,values,status="OK"):
    t=Table(rows=values,names=names,dtype=["U32","f8","f8","f8"])
    v=from_table(t);v.resources[0].infos.append(Info(name="QUERY_STATUS",value=status))
    b=io.BytesIO();writeto(v,b);return b.getvalue()

class FallbackTests(unittest.TestCase):
    def test_alerce_bounded_exact_id_and_content(self):
        row={"candid":"3618400414215015006"}
        session=Session(Response(b"Obj\x01test"))
        a,b=z.alerce_packet("ZTF26abcdefg",row,session=session)
        self.assertEqual(a["state"],"retrieved");self.assertEqual(b,b"Obj\x01test")
        self.assertIn("candid=3618400414215015006",session.calls[0][0])
        self.assertFalse(session.calls[0][1]["allow_redirects"])
        for raw,ctype,status,want in [(b"<html>","text/html",200,"invalid_content_type"),
                                      (b"bad","application/octet-stream",200,"invalid_avro_signature"),
                                      (b"", "application/octet-stream",429,"rate_limited"),
                                      (b"Obj\x01"+b"a"*z.MAX_PACKET,"application/octet-stream",200,"budget_limit")]:
            a,b=z.alerce_packet("ZTF26abcdefg",row,session=Session(Response(raw,status,ctype)))
            self.assertEqual(a["state"],want);self.assertIsNone(b)
        with self.assertRaises(ValueError):z.alerce_packet("ZTF26abcdefg",{"candid":3618400414215015006.0})
    def test_fallback_preserves_attempts_and_parser_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);row={"candid":"123"}
            with patch.object(z,"irsa_packet",return_value=({"state":"no_exact_exposure"},None)), \
                 patch.object(z,"alerce_packet",return_value=({"state":"retrieved","source_url":"https://avro.alerce.online"},b"Obj\x01test")), \
                 patch.object(z,"parse_packet",return_value=({"packet_identity_verified":True},{})) as parser:
                r=z.acquire(None,root,"ZTF26abcdefg",row)
                self.assertEqual(r["provider"],"alerce_original_alert")
                self.assertEqual([x["state"] for x in r["attempts"]],["no_exact_exposure","retrieved"])
                parser.assert_called_once_with(b"Obj\x01test","ZTF26abcdefg",row)
                self.assertTrue((root/"original.avro").exists())
            (root/"original.avro").unlink()
            with patch.object(z,"irsa_packet",return_value=({"state":"no_exact_exposure"},None)), \
                 patch.object(z,"alerce_packet",return_value=({"state":"retrieved","source_url":"https://avro.alerce.online"},b"bad")), \
                 patch.object(z,"parse_packet",side_effect=ValueError("packet identity mismatch")):
                self.assertEqual(z.acquire(None,root,"ZTF26abcdefg",row)["state"],"unavailable")
                self.assertFalse((root/"original.avro").exists())
    def test_typed_votable_validation(self):
        route=(q.HEASARC_VSX,"aavsovsx","name,ra,dec,period","ra","dec","name","heasarc_vsx")
        names=("name","ra","dec","period")
        for raw,status,want in [(votable(names,[("RR Lyr",20.,30.,.56)]),200,"match"),
                                 (votable(names,[]),200,"no_match"),
                                 (votable(names,[],"ERROR"),200,"unavailable"),
                                 (votable(names,[],"OVERFLOW"),200,"unavailable"),
                                 (votable(("other","ra","dec","period"),[]),200,"unavailable"),
                                 (votable(names,[("bad",21.,30.,.56)]),200,"unavailable"),
                                 (b"",429,"rate_limited")]:
            r=q.catalogue_route(20.,30.,5,route,Session(Response(raw,status)))
            self.assertEqual(r["state"],want)
    def test_public_fallback_private_scope(self):
        def tap(endpoint,query,provider,**kw):
            return {"state":"match" if endpoint in (q.IRSA_GAIA,q.HEASARC_VSX) else "rate_limited","provider":provider}
        with patch.object(q,"tap",side_effect=tap) as mock,patch.object(q,"panstarrs",return_value={"state":"no_match"}):
            r=q.catalogs(20.,30.,extended=True)
            self.assertEqual([a["provider"] for a in r["gaia"]],["gaia_dr3","irsa_gaia_dr3"])
            self.assertEqual([a["provider"] for a in r["vsx"]],["vizier_vsx","heasarc_vsx"])
            mock.reset_mock()
            q.catalogs(20.,30.)
            self.assertFalse(any(x.args[0] in (q.IRSA_GAIA,q.HEASARC_VSX) for x in mock.call_args_list))
    def test_local_milliquas_spherical_index_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"milliquas.zip"
            def line(a,b,name):
                return f"{a:11.7f} {b:11.7f}  {name:25s} {'Q':4s}\n"
            with zipfile.ZipFile(p,"w") as f:f.writestr("milliquas.txt",line(359.9999,0.,"wrap")+line(0.,89.9999,"pole"))
            with patch.object(m,"COUNT",2):
                index=m.Milliquas(p,m.digest(p))
                self.assertEqual(index.query(0.,0.,5)["results"][0]["name"],"wrap")
                self.assertEqual(index.query(180.,90.,5)["results"][0]["name"],"pole")
                self.assertEqual(index.query(20.,30.)["state"],"snapshot_no_match_only")
                with self.assertRaises(ValueError):m.Milliquas(p,"a"*64)
            with patch.object(m,"COUNT",3):
                with self.assertRaises(ValueError):m.Milliquas(p,m.digest(p))
    def test_milliquas_historical_negative_scope(self):
        from scripts.benchmark_evidence_revision import fixture,NOW
        from astroscout.scientific_assessment import assess
        from astroscout import candidate_review as policy
        row,s,r,v=fixture()
        negative={"provider":"milliquas_v8_local","state":"snapshot_no_match_only","release":m.RELEASE,
                  "coverage_through_utc":m.CUTOFF,"sha256":"a"*64,"results":[],"truncated":False}
        r["catalogs"]["response"]["milliquas"]=[negative]
        a=assess(row,s,r,v,now=NOW)
        self.assertIn("milliquas_v8_membership_only_not_current_agn_exclusion",a["notes"])
        self.assertTrue(policy.decide(row,s,a,now=NOW)["report_allowed"])
        r["catalogs"]["response"]["milliquas"].append({"state":"match"})
        a=assess(row,s,r,v,now=NOW)
        self.assertIn("catalogs",a["evidence_graph"]["retry_tasks"])
        self.assertFalse(policy.decide(row,s,a,now=NOW)["report_allowed"])
        r["catalogs"]["response"]["milliquas"]=[dict(negative,sha256="bad")]
        self.assertFalse(policy.decide(row,s,assess(row,s,r,v,now=NOW),now=NOW)["report_allowed"])
    def test_conflicting_alert_not_silently_deduplicated(self):
        from astroscout import survey_engine as se
        from test_survey_engine import OID,rubin
        a=rubin(123456789012345678,1)
        b=dict(a,**{"r:psfFlux":2000.})
        self.assertEqual(se.unique_rows([a,dict(a,broker_metadata="extra")],"rubin",OID),[a])
        with self.assertRaises(se.ObservationConflict):se.unique_rows([a,b],"rubin",OID)
        def query(method,url,**kw):
            return {"results":[]} if url==se.MIRROR else [a,b]
        result=se.inspect("rubin",OID,61370,query)
        self.assertEqual(result["state"],"observation_conflict")
        self.assertEqual(result["rows"],[a,b])
        self.assertEqual(result["conflicts"][0]["fields"],["r:psfFlux"])
        from astroscout.review_agent import Live
        with patch.object(se,"inspect",return_value=result):
            x=Live(Path("."),{})("sync",{"survey":"rubin","object_id":OID},{})
            self.assertEqual(x["state"],"unavailable")
            self.assertEqual(x["response"]["state"],"observation_conflict")
    def test_wrong_cone_invalidates_catalogue_clearance(self):
        from scripts.benchmark_evidence_revision import fixture,NOW
        from astroscout.scientific_assessment import assess
        row,s,r,v=fixture()
        r["catalogs"]["response"]["gaia"]=[{"state":"no_match","query_schema":"catalogue-cone-v1",
                     "query_ra_deg":0.,"query_dec_deg":0.,"radius_arcsec":5.}]
        a=assess(row,s,r,v,now=NOW)
        self.assertIn("catalogs",a["evidence_graph"]["retry_tasks"])
        self.assertTrue(any(x["code"]=="catalogue_query_binding_mismatch" for x in a["evidence_graph"]["issues"]))
    def test_private_local_milliquas_no_egress(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"target.json").write_text(json.dumps({"ra_deg":20.,"dec_deg":30.}))
            row={"AS_alias":"AS-021","object_id":"XMO20261128J23062027P2243349","survey":"XMO"}
            with patch.object(q,"catalogs",side_effect=AssertionError),patch.object(q,"tns_lookup",side_effect=AssertionError):
                result=xmo_review(row,p,{},milliquas=SimpleNamespace(query=lambda *a:{"state":"match"}))
            self.assertEqual(result["results"]["milliquas_local"]["state"],"match")
            self.assertEqual(result["results"]["catalogs"]["state"],"privacy_blocked")
if __name__=="__main__":unittest.main()
