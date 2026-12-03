import numpy as np
import pytest
from astroscout.scientific_value import ScientificValue

def test_complementary_evidence_exact_beats_myopic():
    # XOR: individually uninformative, jointly identify the hypothesis.
    w=np.zeros((2,1,2,2))
    for a in range(2):
        for b in range(2):w[a^b,0,a,b]=1
    p=ScientificValue(w,[1,1],[[0,1],[1,0],[.3,.3]],price=.04)
    assert p.choose(0,{},2,method="myopic")["action"] is None
    r=p.choose(0,{},2)
    assert r["action"]==0 and r["model_value"]==pytest.approx(.08)
    assert p.choose(0,{0:1},1)["action"]==1
    assert p.choose(0,{0:1,1:0},0)["terminal_decision"]==1
    assert p.choose(0,{},1)["action"] is None

def test_unavailable_does_not_grant_clearance_and_retraction():
    w=np.ones((2,1,3));w[1,0,1]=100
    p=ScientificValue(w,[1],[[0,1],[1,0],[.25,.25]],required={1:[0]},unavailable={0:[2]})
    assert p.choose(0,{0:1},0)["terminal_decision"]==1
    assert p.choose(0,{0:2},0)["terminal_decision"]!=1
    assert p.choose(0,{},0)["terminal_decision"]!=1
    assert not p.choose(0,{0:1},0)["report_allowed"]

def test_exact_model_value_no_worse_than_fixed_stop():
    rng=np.random.default_rng(42)
    for _ in range(15):
        p=ScientificValue(rng.random((2,2,3,3,3)),[1,2,3],[[0,1],[2,0],[.2,.2]],price=.01)
        for b in range(7):
            r=p.choose(0,{},b)
            assert r["model_value"]<=r["stop_risk"]+1e-10

def test_exhaustive_small_tree_and_unavailable_actions():
    # Compare to an independently enumerated finite tree, not merely stop.
    from functools import lru_cache
    rng=np.random.default_rng(20261203)
    for _ in range(8):
        w=rng.integers(1,10,size=(2,1,2,2,2)).astype(float)
        costs=(1,2,2);loss=np.array([[0,1],[2,0],[.3,.3]])
        model=ScientificValue(w,costs,loss,price=.02)
        scenarios=[(h,(a,b,c),w[h,0,a,b,c]) for h,a,b,c in np.ndindex(2,2,2,2)]
        @lru_cache(None)
        def brute(indices,actions,budget):
            den=sum(scenarios[i][2] for i in indices)
            best=min(sum(scenarios[i][2]*loss[d,scenarios[i][0]] for i in indices)/den for d in range(3))
            for a in actions:
                if costs[a]>budget:continue
                value=.02*costs[a]
                for v in (0,1):
                    group=tuple(i for i in indices if scenarios[i][1][a]==v)
                    if group:value+=sum(scenarios[i][2] for i in group)/den*brute(group,tuple(k for k in actions if k!=a),budget-costs[a])
                best=min(best,value)
            return best
        for b in range(6):
            assert model.choose(0,{},b)["model_value"]==pytest.approx(brute(tuple(range(len(scenarios))),(0,1,2),b))
        assert model.choose(0,{},5,allowed=[])["action"] is None
        with pytest.raises(ValueError):model.choose(0,{},5,allowed=[3])
