import numpy as np
import pytest
from astroscout.casa_cold_start import ColdStart
from astroscout.acquisition import TASKS,COSTS
from astroscout.aea_expected import ExpectedPolicy

def test_partial_prerequisites_no_missing_penalty():
    m=ColdStart({"tns":(4,4)},{"registry_negative":(4,3)})
    assert m.stats["history"]==(0,0)
    assert m.p["history"]==.5 and m.p["tns"]>.5
    assert m.claim_stats["source_reality"]==(0,0)
    s=m.state({"tns":"resolved"},[t for t in TASKS if t!="tns"])
    assert m.value(s,0)[1] is None
    for b in range(1,23):
        v,t=m.value(s,b)
        assert 0<=v<=1 and (t is None or t!="tns" and COSTS[t]<=b)

def test_expected_policy_roundtrip(tmp_path):
    rng=np.random.default_rng(91);y=rng.integers(0,5,36)
    p=rng.dirichlet(np.ones(5),size=(16,len(y)))
    m=ExpectedPolicy().fit(p,y)
    path=tmp_path/"policy.npz";m.save(path);restored=ExpectedPolicy.load(path)
    for b in range(1,9):
        a,s=m.play(p,b);q,c=restored.play(p,b)
        assert np.allclose(a,q) and np.array_equal(s,c) and (s<=b).all()
    with np.load(path) as f:arr={k:f[k] for k in f.files}
    arr["m0_1"]=np.zeros(13);np.savez(path,**arr)
    with pytest.raises(ValueError):ExpectedPolicy.load(path)
