import pytest
from astroscout.acquisition import TASKS,mask
from astroscout.scientific_acquisition import CertificatePlanner
from astroscout.portfolio_acquisition import Portfolio

def test_recourse_envelope_and_exact_reference():
    # Registry known in half the cases; otherwise image can yield a finding.
    # Same independent model for both candidates.
    a={"tokens":["known","supported","quiet","supported","negative","negative"],
       "certificates":[["known_event",mask(["tns"])]]}
    b={"tokens":["negative","supported","quiet","supported","negative","negative"],
       "certificates":[["source_reality",mask(["image"])]]}
    m=CertificatePlanner([a,b],price=.01)
    p=Portfolio(m)
    x=p.state({},["tns","image"])
    y=p.state({"tns":"negative"},["image"])
    for budget in range(13):
        r=p.choose([x,y],budget)
        exact=p.choose([x,y],budget,"exact")
        assert r["model_value"]>=r["separable_value"]-1e-10
        assert r["model_value"]<=exact["model_value"]+1e-10
        if r["action"]:
            assert m.costs[r["action"][1]]<=budget
        assert sum(r["quotas"])<=budget
        assert not r["report_allowed"]

def test_unsupported_and_terminal_never_requeried():
    m=CertificatePlanner([{"tokens":["known"]*6,"certificates":[["known_event",mask(["tns"])]]}])
    p=Portfolio(m)
    x=p.state({"tns":"unseen"},TASKS,actual_utility=.125)
    y=p.state({"tns":"known"},TASKS,terminal=True,actual_utility=1.)
    assert p.choose([x,y],12)["action"] is None
    assert p.choose([x,y],12)["model_value"]==pytest.approx(1.125)
    with pytest.raises(ValueError):p.choose([x,y],65)

def test_strict_value_of_reallocating_unused_quota():
    from astroscout.acquisition import COSTS
    a={"tokens":["known","supported","quiet","supported","negative","negative"],
       "certificates":[["known_event",mask(["tns"])]]}
    b={"tokens":["negative","supported","quiet","supported","negative","negative"],
       "certificates":[["source_reality",mask(["image"])]]}
    model=CertificatePlanner([a,b],costs=dict(COSTS,image=4),price=.01)
    p=Portfolio(model)
    st=p.state({},["tns","image"])
    q=p.choose([st,st],8)
    exact=p.choose([st,st],8,"exact")
    assert q["model_value"]>q["separable_value"]+1e-6
    assert q["model_value"]<=exact["model_value"]+1e-10
