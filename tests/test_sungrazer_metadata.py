import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from astropy.io import fits
from astroscout.sungrazer import Frame, download, lasco_c3_bleed_mask, load, _exposure_midpoint


class MetadataTests(unittest.TestCase):
    def test_lasco_uses_exposure_midpoint_and_header_value(self):
        h=fits.Header({"DATE-OBS":"2026/12/02","TIME-OBS":"23:59:58","EXPTIME":6.0})
        self.assertEqual(_exposure_midpoint(h,"c3"),datetime(2026,12,3,0,0,1,tzinfo=timezone.utc))
        h["MID_DATE"]=61377
        h["MID_TIME"]=1.5
        self.assertEqual(_exposure_midpoint(h,"c3"),datetime(2026,12,3,0,0,1,500000,tzinfo=timezone.utc))

    def test_ccor_contradictory_average_is_rejected(self):
        h=fits.Header({"DATE-OBS":"2026-12-03T02:00:00","DATE-BEG":"2026-12-03T02:00:00",
                      "DATE-END":"2026-12-03T02:00:30","DATE-AVG":"2026-12-03T02:15:00"})
        with self.assertRaisesRegex(ValueError,"outside"):
            _exposure_midpoint(h,"ccor2")

    def test_ccor_rolling_list_is_restricted_to_requested_utc_date(self):
        stale="CCOR2_1A_20261202T234514_V00_NC.fits"
        future="CCOR2_1A_20261204T004514_V00_NC.fits"
        today=[f"CCOR2_1A_20261203T0{n}4514_V00_NC.fits" for n in range(5)]
        html="".join(f'<a href="{n}">{n}</a>' for n in [stale,*today,future])
        def fetch(url,cap):
            return html.encode() if url.endswith("/") else b"SIMPLE  ="
        with TemporaryDirectory() as tmp, patch("astroscout.sungrazer.get",side_effect=fetch):
            self.assertEqual([r["name"] for r in download("ccor2","2026-12-03",tmp,5)],today)

    def test_ccor_float_blanks_are_masked_in_native_pixels(self):
        header=fits.Header({"INSTRUME":"CCOR2","LEVEL":"1A","DATE-AVG":"2026-12-03T02:00:15",
                            "CTYPE1":"HPLN-ZPN","CTYPE2":"HPLT-ZPN","CUNIT1":"deg","CUNIT2":"deg",
                            "CRPIX1":32.5,"CRPIX2":32.5,"CRVAL1":0.,"CRVAL2":0.,
                            "CDELT1":.01,"CDELT2":.01,"PV2_1":1.})
        data=np.ones((64,64),dtype=np.float32)
        data[25,21]=0
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"ccor2.fits"
            fits.PrimaryHDU(data,header).writeto(path)
            frame=load(path,"ccor2")
        self.assertTrue(np.isnan(frame.data[25,21]))
        self.assertEqual(frame.data[25,22],1.)

    def test_c3_spike_warning_keeps_compact_bright_control(self):
        header={"BITPIX":16,"EXPTIME":10.,"DATAMAX":12000.,"DATAAVG":1300.}
        data=np.full((64,64),130.,dtype=np.float32)
        data[23,20:34]=1200.
        data[45:49,45:49]=1200.
        frame=Frame("test.fts","",0.,"c3",(),data,header)
        mask=lasco_c3_bleed_mask(frame)
        self.assertTrue(mask[24,25])
        self.assertTrue(mask[23,34])
        self.assertFalse(mask[46,46])
        self.assertEqual(data[23,25],1200.)
