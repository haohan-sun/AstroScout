import numpy as np
import pytest
pytest.importorskip("torch")
from astroscout.hybrid import physical_score,fused_score,peaks

def test_physical_statistic_and_mask():
    features=np.zeros((6,64,64),np.float32)
    features[4]=2.8/4
    y,x=np.mgrid[:64,:64]
    source=10*np.exp(-((x-30)**2+(y-31)**2)/(2*(2.8/2.35482)**2))
    features[2]=np.arcsinh(source)
    valid=np.ones((64,64),bool)
    score=physical_score(features,valid)
    assert np.unravel_index(np.argmax(score),score.shape)==(31,30)
    assert score[31,30]>10
    valid[31,30]=False
    assert not np.isfinite(physical_score(features,valid)[31,30])

def test_learned_correction_bounded():
    p=np.array([[4.,8.]])
    np.testing.assert_allclose(fused_score(p,np.array([[100.,-100.]])),[[6.25,5.75]])


def test_full_grid_consistency(tmp_path):
    import torch
    from types import SimpleNamespace
    from astroscout.learning import AstroScoutNet
    from astroscout.hybrid import infer
    model=AstroScoutNet()
    for param in model.parameters():
        param.data.zero_()
    ckpt=tmp_path/"zero.pt"
    torch.save({"architecture":"astroscout","model":model.state_dict()},ckpt)
    y,x=np.mgrid[:113,:115]
    science=(20*np.exp(-((x-64)**2+(y-65)**2)/(2*1.2**2))).astype("f4")
    ref=np.zeros_like(science)
    result=SimpleNamespace(science=science,reference=ref,difference=science,
        variance=np.ones_like(science),mask=np.zeros_like(science,dtype=bool),
        metadata={"science_fwhm_pixels":2.8258,"reference_fwhm_pixels":2.8258},wcs=None)
    tiled=infer(result,ckpt,5.,tile_size=64)
    whole=infer(result,ckpt,5.,tile_size=128)
    assert len(tiled)==len(whole)==1
    assert (tiled[0]["x"],tiled[0]["y"])==(64,65)
    assert tiled[0]["score"]==pytest.approx(whole[0]["score"],abs=1e-5)
