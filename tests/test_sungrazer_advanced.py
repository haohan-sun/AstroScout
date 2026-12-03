import numpy as np
import pytest
from unittest.mock import patch
from astroscout.sungrazer_beam import beam_tracks
from astroscout.sungrazer_stack import StackConfig,shift_and_stack,StackBudgetError
from astroscout.sungrazer_geometry import project,ray,triangulate,header_observer,AU,RSUN
from astroscout.sungrazer import Frame

def test_beam_retains_alternative_after_missed_seed_and_curvature():
    t=np.arange(9)*.25
    xy=np.column_stack((10+12*t+4*t*t,50-8*t))
    points=[np.array([[x,y,4.],[x+1.2,y+.3,6.]]) if i not in (1,5) else np.empty((0,3)) for i,(x,y) in enumerate(xy)]
    r=beam_tracks(points,t,tolerance=3.,max_speed=50.,max_acceleration=20.)
    assert any(len(h["hits"])>=7 and h["missing_frame_indices"]==[1,5] for h in r["tracks"])
    assert not r["search_complete"]
    assert beam_tracks(points,t,seed_cap=1)["state"]=="budget_exceeded"

def test_quadratic_subthreshold_stack_and_budget():
    t=np.linspace(-1,1,9);yy,xx=np.mgrid[:64,:64];rng=np.random.default_rng(7)
    center=np.array([32.,30.]);v=np.array([6.,0.]);a=np.array([12.,0.])
    coords=center+t[:,None]*v+.5*t[:,None]**2*a
    cube=np.array([rng.normal(0,.35,xx.shape)+3.2*np.exp(-((xx-x)**2+(yy-y)**2)/2) for x,y in coords],np.float32)
    with patch("astroscout.sungrazer_stack.score_maps",return_value=cube):
        cfg=StackConfig(max_speed=18,velocity_step=6,max_acceleration=12,acceleration_step=12,threshold=5.,max_templates=256)
        r=shift_and_stack(cube,t,cfg)
        assert any(np.linalg.norm(np.asarray(h["reference_xy"])-center)<2 and np.linalg.norm(np.asarray(h["acceleration_px_hour2"])-a)<5 for h in r["hypotheses"])
        with pytest.raises(StackBudgetError):
            shift_and_stack(cube,t,StackConfig(max_speed=18,velocity_step=6,max_acceleration=12,acceleration_step=12,max_templates=8))

def test_observer_projection_and_parallax():
    a=np.array([AU,0.,0.]);b=np.array([AU*np.cos(.15),AU*np.sin(.15),0.]);x=np.array([2*RSUN,4*RSUN,RSUN])
    xy=project(a,x-a)
    np.testing.assert_allclose(ray(a,xy),(x-a)/np.linalg.norm(x-a),atol=1e-12)
    r=triangulate(a,xy,b,project(b,x-b),sigma_arcsec=5.)
    np.testing.assert_allclose(r["position_hci_km"],x,atol=.01)
    assert r["separation_km"]<.01
    assert triangulate(a,xy,a,xy)["state"]=="baseline_too_short"

def test_header_units_checked():
    for camera,observer,factor in (("ccor1","GOES-19",1000),("ccor2","SOLAR-1",1)):
        h=dict(OBSERVER=observer,HCIX_OBS=AU*factor,HCIY_OBS=0,HCIZ_OBS=0,DSUN_OBS=AU*1000)
        f=Frame("test","a"*64,0,camera,(),np.zeros((64,64)),h)
        v,r=header_observer(f);np.testing.assert_allclose(v,[AU,0,0])
        h["DSUN_OBS"]=AU*2000
        with pytest.raises(ValueError):header_observer(f)

def test_shared_soho_angular_association():
    from astroscout.sungrazer_geometry import associate
    from datetime import datetime,timezone
    def sequence(camera,offset):
        fs=[];obs=[]
        for i in range(4):
            t=1800000000.+i*720+offset
            f=Frame(str(i),camera+str(i),t,camera,(),np.zeros((64,64)),{})
            fs.append(f)
            obs.append({"sha256":f.digest,"utc":datetime.fromtimestamp(t,timezone.utc).isoformat(),
                        "solar_x_arcsec":4000+(t-1800000000)*.2,"solar_y_arcsec":1000-(t-1800000000)*.1})
        return fs,{"observations":obs}
    a,x=sequence("c2",0);b,y=sequence("c3",120)
    r=associate(a,x,b,y)
    assert r["state"]=="angularly_compatible_unverified" and not r["report_allowed"]
    for o in y["observations"]:o["solar_x_arcsec"]+=1000
    assert associate(a,x,b,y)["state"]=="inconclusive"
