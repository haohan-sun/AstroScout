import unittest
from astroscout.data.tns import cone_search

ENV={"TNS_API_KEY":"synthetic-key","TNS_BOT_ID":"1","TNS_BOT_NAME":"test"}
class Response:
    def __init__(self,payload,status=200):
        self.payload=payload
        self.status_code=status
    def raise_for_status(self):
        if self.status_code>=400:raise RuntimeError("http error")
    def json(self):return self.payload

class TNSTest(unittest.TestCase):
    def test_no_key(self):
        self.assertEqual(cone_search(10.,-20.,environ={})["state"],"not_configured")
    def test_success(self):
        for rows,state in (([],"no_match"),([{"objname":"2026alpx","prefix":"AT"},
                                           {"objname":"20230621B","prefix":"FRB"}],"match")):
            for data in (rows,{"reply":rows}):
                with self.subTest(data=data):
                    r=cone_search(10.,-20.,environ=ENV,post=lambda *a,**kw:Response({"id_code":200,"data":data}))
                    self.assertEqual(r["state"],state)
                    self.assertEqual(r["results"],rows)
                    self.assertNotIn("synthetic-key",str(r))
    def test_schema_failure(self):
        r=cone_search(10.,-20.,environ=ENV,post=lambda *a,**kw:Response({"id_code":200}))
        self.assertEqual(r["state"],"unavailable")
    def test_rate_limit(self):
        r=cone_search(10.,-20.,environ=ENV,post=lambda *a,**kw:Response({},429))
        self.assertEqual(r["state"],"rate_limited")
    def test_failed_and_malformed_searches_never_clear(self):
        for status,payload,state in (
            (200,{"id_code":403,"data":[]},"unavailable"),
            (200,{"id_code":200,"data":{}},"unavailable"),
            (200,{"id_code":200,"data":{"reply":{}}},"unavailable"),
            (200,{"id_code":200,"data":[{"objname":" " }]},"unavailable"),
            (200,{"id_code":200,"data":[{"objname":123}]},"unavailable"),
            (200,{"id_code":200,"data":[{"objname":"invalid\nname"}]},"unavailable"),
            (401,{"id_code":200,"data":[]},"unavailable"),
            (403,{"id_code":200,"data":[]},"unavailable"),
            (429,{"id_code":200,"data":[]},"rate_limited"),
        ):
            with self.subTest(status=status,payload=payload):
                result=cone_search(10.,-20.,environ=ENV,post=lambda *a,**kw:Response(payload,status))
                self.assertEqual(result["state"],state)
    def test_invalid_coordinates(self):
        with self.assertRaises(ValueError):cone_search(360.,0.,environ=ENV)
if __name__=="__main__":unittest.main()
