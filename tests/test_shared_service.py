import pytest
from astroscout.shared_service import ServiceHealth,Route,ServicePlanner
from astroscout.portfolio_acquisition import Portfolio
from astroscout.scientific_acquisition import CertificatePlanner
from astroscout.acquisition import mask

def test_shared_failure_recovery_censor_and_duplicate():
    h=ServiceHealth()
    p=h.probability("a",0)
    h.observe("a",0,False,"r1")
    low=h.probability("a",0)
    assert low<p
    assert not h.observe("a",0,False,"r1")
    assert h.probability("a",0)==low
    assert not h.observe("a",0,False,"r2",censored=True)
    assert h.probability("a",0)==low
    assert h.probability("b",0)==p
    assert h.probability("a",20)>low
    with pytest.raises(ValueError):h.probability("a",19)

def test_failed_route_changes_operational_choice_not_science():
    m=CertificatePlanner([{"tokens":["known"]*6,"certificates":[["known_event",mask(["tns"])]]}])
    p=Portfolio(m);h=ServiceHealth()
    a=Route("tns","primary",2);b=Route("tns","backup",3)
    q=ServicePlanner(p,[a,b],h)
    s=p.state({},["tns"])
    before=p.value(s,0)
    for i in range(3):h.observe("primary",i,False,str(i))
    choice,receipt=q.choose([s,s],3,3,{})
    assert choice[1]==b and not receipt["report_allowed"]
    assert p.value(s,0)==before
    assert q.choose([s,s],1,3,{})[0] is None
    assert q.choose([s,s],3,3,{(0,"tns"):2,(1,"tns"):2})[0] is None

def test_mixture_normalization_and_causal_recovery():
    h=ServiceHealth("mixture")
    start=h.probability("a",0)
    for t in range(5):h.observe("a",t,False,str(t))
    low=h.probability("a",4)
    assert low<start
    assert h.probability("a",20)>low
    assert sum(h.health["a"].mixture_weights)==pytest.approx(1.)
    assert all(0<=v<=1 for v in h.health["a"].mixture_up)
    h.observe("a",20,True,"recovery")
    assert h.probability("a",20)>low
