from types import SimpleNamespace
from unittest.mock import patch
import pytest
import requests
from astroscout.bot_runtime import Store
from astroscout.network_budget import NetworkBudget,NetworkBudgetExceeded

def test_persistent_budget_cooldown_and_no_sensitive_url(tmp_path):
    s=Store(tmp_path);b=NetworkBudget(s,10,3,2)
    x=b.reserve("https://example.org/private?token=secret",100)
    b.finish(x,429,{"Retry-After":"90"},100)
    with pytest.raises(NetworkBudgetExceeded):b.reserve("https://example.org/foo",189)
    s.close();s=Store(tmp_path);b=NetworkBudget(s,10,3,2)
    b.reserve("https://example.org/foo",191)
    with pytest.raises(NetworkBudgetExceeded):b.reserve("https://example.org/foo",192)
    b.reserve("https://other.example/foo",192)
    with pytest.raises(NetworkBudgetExceeded):b.reserve("https://other.example/foo",193)
    assert b.summary()["attempted"]==3
    assert all("secret" not in str(tuple(r)) for r in s.db.execute("SELECT * FROM http_attempts"))
    with pytest.raises(ValueError):NetworkBudget(s,10,4,2)
    s.close()

def test_guard_actual_requests_send_with_fake_transport(tmp_path):
    s=Store(tmp_path);b=NetworkBudget(s,11,2,1);calls=[]
    def fake(adapter,req,*a,**kw):
        calls.append(req.url);return SimpleNamespace(status_code=200,headers={})
    with patch.object(requests.adapters.HTTPAdapter,"send",fake):
        with b.guard(clock=lambda:100):
            adapter=requests.adapters.HTTPAdapter()
            req=requests.Request("GET","https://example.org/").prepare()
            adapter.send(req)
            with pytest.raises(NetworkBudgetExceeded):adapter.send(req)
        assert len(calls)==1
    assert b.summary()["attempted"]==1
    s.close()
