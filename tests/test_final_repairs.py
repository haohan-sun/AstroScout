import math
from unittest.mock import patch
import numpy as np
from scipy.special import log_ndtr
from astroscout.sungrazer import Frame,register,native_field_search
from astroscout.early_evidence import score,diagnostic
from astroscout.bot_runtime import Store
from scripts.benchmark_evidence_revision import fixture,NOW

def test_native_field_no_outer_radius_and_boundary_association():
    # Synthetic registered C2: moving from core through old outer radius.
    n=9; shape=(128,128)
    h={"CRPIX1":64.,"CRPIX2":64.,"CDELT1":100.,"CDELT2":100.,"CROTA2":0.}
    fs=[Frame(str(i),str(i),i*720.,"c2",(),np.ones(shape,dtype=np.float32),h) for i in range(n)]
    core,_,_=register(fs);wide,_,_=register(fs,native_field=True)
    assert np.isfinite(wide).sum()>np.isfinite(core).sum()
    assert not np.isfinite(wide[:,63,63]).any()
    # A known score field isolates trajectory association from image filtering.
    maps=np.zeros((n,*shape),dtype=np.float32)
    for i in range(n):maps[i,63,110+2*i]=6.
    with patch("astroscout.sungrazer.score_maps",return_value=maps):
        r,_=native_field_search(fs)
    assert r["state"]=="bounded_screening"
    assert any(len(t["observations"])==9 and t["crosses_former_outer_boundary"] for t in r["tracks"])
    assert r["max_sampled_radius_arcsec"]>6900

def test_signed_anchor_integral_tail():
    # Exact integral of N(anchor|A,sd) times repeated Gaussian prior
    # observations, conditional on A>=0. The posterior mode is far below
    # the first of the old 128 equal-mass nodes.
    a=100.;e=5.;sd=.05;sig=.01;n=16
    precision=1/sd**2+n/sig**2
    mu=(1/sd**2)/precision;w=precision**-.5
    expected=.5*((mu-1)/sd)**2+.5*n*(mu/sig)**2-math.log(w/sd)-float(log_ndtr(mu/w)-log_ndtr(1/sd))
    result=score(a,e,[(0.,1.,False)]*n,0.)
    assert abs(result["log_likelihood_ratio"]-expected)<1e-8
    assert result["log_likelihood_ratio"]<210

def test_censored_integral_agrees_with_reference_quad():
    from scipy.integrate import quad
    from scipy.special import ndtr
    a,e=100.,8.
    data=[(25.,5.,True)]*4
    sd=e/a;sig=.05;lim=.25
    def f(x):
        z=(ndtr((lim-x)/sig)-ndtr((-lim-x)/sig))**4
        return math.exp(-.5*((x-1)/sd)**2)*z/(sd*math.sqrt(2*math.pi)*ndtr(1/sd))
    v=quad(f,0,2,epsabs=1e-23,epsrel=1e-9)[0]
    expected=4*math.log(ndtr(lim/sig)-ndtr(-lim/sig))-math.log(v)
    assert abs(score(a,e,data,0.)["log_likelihood_ratio"]-expected)<1e-6

def test_malformed_diagnostic_is_not_evidence():
    row,s,r,v=fixture()
    s["rows"]=[None]
    assert diagnostic(row,s,r)["state"]=="unavailable"

def test_acquisition_cohort_one_object_one_earliest_version(tmp_path):
    row,s,r,v=fixture()
    store=Store(tmp_path)
    try:
        alias=row["AS_alias"]
        with store.db:
            store._register(row,"archive",0.)
            store.db.execute("INSERT INTO acquisition_cohorts(alias,version,mask,time) VALUES (?,?,?,?)",(alias,"v1",3,10))
            store.db.execute("INSERT INTO acquisition_cohorts(alias,version,mask,time) VALUES (?,?,?,?)",(alias,"v2",63,20))
        assert store.acquisition_cohorts("other",row["survey"])==[3]
    finally:store.close()

def test_prospective_study_cannot_reactivate_closed_window(tmp_path):
    from datetime import datetime,timezone,timedelta
    from astroscout.prospective import configure
    import pytest
    s=Store(tmp_path)
    try:
        t=datetime(2026,1,1,tzinfo=timezone.utc)
        def spec(k,start,end):
            return {"study_id":k,"start_utc":(t+timedelta(days=start)).isoformat(),"end_utc":(t+timedelta(days=end)).isoformat()}
        old=spec("old",1,2);new=spec("new",3,4)
        configure(s,old,now=t)
        configure(s,new,now=t+timedelta(days=2))
        with pytest.raises(ValueError):configure(s,old,now=t+timedelta(days=3))
        with pytest.raises(ValueError):configure(s,new,now=t+timedelta(days=4))
        assert s.getmeta("prospective_study")=="new"
    finally:s.close()
