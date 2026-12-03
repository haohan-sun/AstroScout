import numpy as np
from unittest.mock import patch
from astroscout import sungrazer as s

def test_missing_peak_does_not_count_as_detection():
    times=np.arange(7)*.2
    pts=[np.array([[20.+3*i,30.-2*i,4.]]) if i!=3 else np.empty((0,3)) for i in range(7)]
    assert s.tracks(pts,times)==[]
    r=s.tracks(pts,times,max_missed=1)
    assert len(r)==1 and len(r[0]["hits"])==6
    assert r[0]["missing_frame_indices"]==[3]
    assert 3 not in [i for i,j in r[0]["hits"]]

def test_edge_pass_separate_mask_and_budget():
    n=7
    frames=[s.Frame(str(i),str(i),i*720.,"c2",(),np.ones((64,64)),{}) for i in range(n)]
    maps=np.zeros((n,64,64),dtype=np.float32)
    for i in range(n):
        maps[i,35-i,20+3*i]=3.6
    with patch.object(s,"register",return_value=(maps,frames[0],1)) as reg,patch.object(s,"score_maps",return_value=maps):
        r=s.c2_edge_search(frames,peak_cap=0)
        assert r["state"]=="budget_exceeded" and r["reason"]=="peak_cap"
        assert reg.call_args.kwargs["radii"]==(5350.,6900.)
        r=s.c2_edge_search(frames,pair_cap=0)
        assert r["state"]=="budget_exceeded" and r["reason"]=="seed_pair_cap"
