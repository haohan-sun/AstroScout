import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from astroscout.ztf_original import exact_id,select_exposure,bounded_gzip,parse_packet
from astroscout.extra_sources import lasair_rubin
from astroscout.xmo_followup import frame_header,covers,pairs,forced

class ExtendedTests(unittest.TestCase):
    def test_exact_pid(self):
        row={"pid":"3618400414215","mjd":61372.4}
        correct=SimpleNamespace(metadata={"pid":"3618400414215","obsjd":"2461372.9"})
        wrong=SimpleNamespace(metadata={"pid":"3618400414216","obsjd":"2461372.9"})
        self.assertIs(select_exposure([wrong,correct],row),correct)
        self.assertIsNone(select_exposure([wrong],row))
        self.assertIsNone(select_exposure([correct,correct],row))
        with self.assertRaises(ValueError):exact_id(3618400414215015006.0)
    def test_bounded_gzip(self):
        import gzip
        self.assertEqual(bounded_gzip(gzip.compress(b"SIMPLE test")),b"SIMPLE test")
        with self.assertRaises(ValueError):bounded_gzip(gzip.compress(b"SIMPLE"+b"x"*100),cap=10)
    def test_original_packet_identity_mismatch(self):
        p={"objectId":"ZTF26abcdefg","candid":123,"candidate":{"candid":123,"pid":11}}
        with patch("fastavro.reader",return_value=iter([p])):
            with self.assertRaisesRegex(ValueError,"identity mismatch"):
                parse_packet(b"x","ZTF26abcdefh",{"candid":"123","pid":"11"})
    def test_lasair_broker_not_configured(self):
        with patch.dict("os.environ",{},clear=True):
            self.assertEqual(lasair_rubin("171171984795238405",[])["state"],"not_configured")
    def test_lasair_exact_conflict(self):
        oid="171171984795238405"
        a={"r:diaSourceId":"171171984795238406","r:psfFlux":100.}
        class Session:
            def post(self,*args,**kwargs):
                return SimpleNamespace(status_code=200,content=b"fixture",raise_for_status=lambda:None,
                    json=lambda:{"objectId":oid,"candidates":[{"diaSourceId":a["r:diaSourceId"],"psfFlux":200.}]})
        r=lasair_rubin(oid,[a],session=Session(),token="fixture")
        self.assertEqual(r["state"],"incomplete")
        self.assertEqual(len(r["conflicts"]),1)
    def test_wcs_and_forced_signed_measurement(self):
        from astropy.wcs import WCS
        from astropy.io import fits
        w=WCS(naxis=2)
        w.wcs.crpix=[33,33];w.wcs.cdelt=[-.0003,.0003];w.wcs.crval=[20.,30.];w.wcs.ctype=["RA---TAN","DEC--TAN"]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"science.fts";h=w.to_header()
            h["DATE-OBS"]="2026-12-01T00:00:00";h["FILTER"]="r";h["INSTRUME"]="camera";h["TELESCOP"]="HMT";h["IMAGETYP"]="Light Frame"
            fits.writeto(path,np.ones((65,65),dtype=np.float32),h)
            f=frame_header(path)
            self.assertTrue(covers(f,20.,30.))
            self.assertFalse(covers(f,80.,30.))
            g=dict(f,mjd=f["mjd"]-1,path="ref")
            chosen,n=pairs([f,g],20.,30.)
            self.assertEqual(n,2)
            self.assertEqual(len(chosen),1)
        y,x=np.indices((13,13));psf=np.exp(-((x-6)**2+(y-6)**2)/4.5);psf/=psf.sum()
        image=np.zeros((65,65));image[26:39,26:39]=-100*psf
        r=SimpleNamespace(wcs=w,difference=image,variance=np.ones_like(image),mask=np.zeros_like(image,dtype=bool),
            psf=psf,metadata={"score_noise_inflation":1.})
        result=forced(r,20.,30.)
        self.assertEqual(result["state"],"measured")
        self.assertAlmostEqual(result["flux_counts"],-100,delta=.01)
        r.mask[32,32]=True
        self.assertEqual(forced(r,20.,30.)["state"],"masked_or_invalid_coverage")

if __name__=="__main__":unittest.main()
