import json
from unittest.mock import patch
import pytest
from astroscout.offline_batch import run
from astroscout.runtime_maintenance import inventory

def test_local_coronagraph_batch_reuses_and_detects_tampering(tmp_path):
    root=tmp_path/"fits";camera=root/"c2";camera.mkdir(parents=True)
    for i in range(5):(camera/f"{i}.fits").write_bytes(bytes([i]))
    out=tmp_path/"results"
    with patch("astroscout.sungrazer.search",return_value={"groups":[]}) as search:
        first=run(root,out)
        second=run(root,out)
        assert first["cameras"]["c2"]["state"]=="screened"
        assert second["cameras"]["c2"]["state"]=="reused"
        assert search.call_count==1
        p=out/first["cameras"]["c2"]["file"]
        item=json.loads(p.read_text());item["result"]["groups"]=[1];p.write_text(json.dumps(item))
        with pytest.raises(ValueError,match="integrity"):run(root,out)

def test_inventory_is_nondestructive(tmp_path):
    p=tmp_path/"state.sqlite3";p.write_bytes(b"abc")
    r=inventory(tmp_path)
    assert r["total_bytes"]==3 and r["deleted"]==0 and p.read_bytes()==b"abc"
