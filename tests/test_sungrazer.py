import unittest,tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astroscout.sungrazer import Frame,load,peaks,tracks,search,url_for
class SungrazerTests(unittest.TestCase):
    def test_motion_and_cosmic_ray(self):
        rng=np.random.default_rng(17);y,x=np.mgrid[:128,:128]
        cube=[]
        for i in range(8):
            a=rng.normal(0,1,(128,128))+20*np.exp(-((x-20-4*i)**2+(y-95+3*i)**2)/2)
            a[10+2*i,100-i]=100
            cube.append(a)
        p=peaks(np.array(cube),threshold=5,cap=40);r=tracks(p,np.arange(8)*.2)
        self.assertTrue(any(len(t["hits"])==8 and np.linalg.norm(np.asarray(t["velocity_px_hour"])-[20,-15])<2 for t in r))
        self.assertEqual(tracks([np.array([[12.,15.,9.]])]*8,np.arange(8)*.2),[])
        self.assertEqual(tracks(p[:4],np.arange(4)*.2),[])
    def test_incompatible_instrument_and_duplicate_frames(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"sample.fts";h=fits.Header()
            for k,v in {"DATE-OBS":"2026/12/02","TIME-OBS":"12:00:00","INSTRUME":"LASCO","DETECTOR":"C2","TELESCOP":"SOHO","CTYPE1":"SOLAR-X","CTYPE2":"SOLAR-Y","CUNIT1":"ARCSEC","CUNIT2":"ARCSEC","CRVAL1":0.,"CRVAL2":0.,"CDELT1":11.9,"CDELT2":11.9,"CRPIX1":64.,"CRPIX2":64.,"CROTA2":13.,"EXPTIME":20.,"FILTER":"Orange","POLAR":"Clear"}.items():h[k]=v
            fits.PrimaryHDU(np.ones((128,128)),h).writeto(p)
            f=load(p,"c2");a,b=f.world(24.,35.);x,y=f.pixel(a,b)
            self.assertAlmostEqual(x,24.);self.assertAlmostEqual(y,35.)
            with self.assertRaises(ValueError):load(p,"c3")
            r=search([p]*5,"c2")
            self.assertFalse(r["report_allowed"]);self.assertEqual(r["groups"],[])
            self.assertEqual(r["rejected"][0]["reason"],"duplicate exposure")
    def test_urls(self):
        self.assertTrue(url_for("c2","2026-12-02").endswith("/261202/c2/"))
        self.assertTrue(url_for("ccor2","2026-12-02").endswith("/ccor2/fits/"))
        with self.assertRaises(ValueError):url_for("c2","../")
if __name__=="__main__":unittest.main()
