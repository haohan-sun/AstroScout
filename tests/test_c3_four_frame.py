import numpy as np
import pytest
from astroscout.sungrazer import tracks
from astroscout.sungrazer_beam import beam_tracks
from astroscout.sungrazer_stack import shift_and_stack,StackConfig
@pytest.mark.parametrize("angle",np.linspace(0,2*np.pi,16,endpoint=False))
def test_four_frame_all_angles(angle):
    t=np.array([0,.19,.41,.72]); v=12*np.array([np.cos(angle),np.sin(angle)])
    xy=np.array([32.,32.])+t[:,None]*v
    p=[np.array([[x,y,8.]]) for x,y in xy]
    r=tracks(p,t,min_hits=4)
    assert len(r)==1 and len(r[0]["hits"])==4
    assert np.linalg.norm(np.array(r[0]["velocity_px_hour"])-v)<1e-5
    b=beam_tracks(p,t,min_hits=4)
    assert any(len(x["hits"])==4 for x in b["tracks"])

def test_four_frame_stack_explicit():
    rng=np.random.default_rng(93);t=np.array([0,.2,.4,.6])
    yy,xx=np.mgrid[:64,:64];cube=[]
    for q in t:
        cube.append(rng.normal(0,1,(64,64))+25*np.exp(-((xx-30-12*q)**2+(yy-30+12*q)**2)/2))
    r=shift_and_stack(np.array(cube),t,StackConfig(min_frames=4,max_speed=24,velocity_step=6))
    assert isinstance(r["hypotheses"],list)
    assert r["hypotheses"],r
