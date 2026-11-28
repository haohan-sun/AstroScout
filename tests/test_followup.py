from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from astropy.wcs import WCS
from astroscout.followup import compare_epoch


def fixture():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150, 30]
    wcs.wcs.crpix = [20, 20]
    wcs.wcs.cdelt = [-1/3600, 1/3600]
    c = SimpleNamespace(ra=150., dec=30., snr=8., mag=18.)
    a = SimpleNamespace(metadata={"science_path":"a.fits","reference_path":"r.fits","observation_mjd":60000.,"filter":"g"})
    b = SimpleNamespace(metadata={"science_path":"b.fits","reference_path":"r.fits","observation_mjd":60001.,"filter":"g"},
                        wcs=wcs, mask=np.zeros((40,40),bool), score=np.ones((40,40)), candidates=[c])
    return a,b,c


def test_followup_recovers_and_marks_shared_reference():
    a,b,c = fixture()
    evidence=compare_epoch(a,b,c)
    assert evidence["recovered"] and evidence["covered"]
    assert evidence["independent_science_exposure"] and evidence["shared_reference"]
    assert evidence["elapsed_days"] == 1
    b.candidates=[]
    assert not compare_epoch(a,b,c)["recovered"]
    b.mask[19,19]=True
    assert not compare_epoch(a,b,c)["covered"]


@pytest.mark.parametrize("field,value",[("science_path","a.fits"),("observation_mjd",60000.),("filter","r")])
def test_followup_rejects_invalid_epoch(field,value):
    a,b,c=fixture()
    b.metadata[field]=value
    with pytest.raises(ValueError):
        compare_epoch(a,b,c)
