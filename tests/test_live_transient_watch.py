import json
import pytest
import requests

from scripts import live_transient_v2 as live


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source(oid, sid="101", **fields):
    return {
        "r:diaObjectId": oid, "r:diaSourceId": sid, "r:visit": 100001,
        "r:midpointMjdTai": 60001.0, "r:band": "g", "r:psfFlux": 100.0,
        "r:psfFluxErr": 10.0, "r:snr": 10.0, "r:reliability": .99,
        **fields,
    }


class Reply:
    headers = {}
    status_code = 200

    def __init__(self, payload):
        self.payload = payload
        self.content = json.dumps(payload).encode()

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


def test_watch_outside_tags_preserves_history_revises_withdrawal(tmp_path, monkeypatch):
    oid = "171141214493999118"
    watch = tmp_path / "watch-list.json"
    watch.write_text(json.dumps([oid]), encoding="utf-8")
    root = tmp_path / "runs"
    rows = [source(oid)]
    sent = []

    def request(method, url, **kwargs):
        if url.endswith("/tags"):
            return Reply([])
        assert url == live.BASE + "sources"
        sent.append(kwargs["json"]["diaObjectId"])
        if rows is None:
            raise requests.Timeout("fake timeout")
        return Reply(rows)

    monkeypatch.setattr(live.requests, "request", request)

    def run():
        previous = set(root.glob("v2-live-*"))
        live.main(["--root", str(root), "--watch-list", str(watch)])
        out, = set(root.glob("v2-live-*")) - previous
        assert read(out / "ranked.json") == []
        assert read(out / "manifest.json")["watch"]["attempted"] == 1
        return read(out / "watch.json")["targets"][0]

    first = run()
    assert first["status"] == "changed"
    assert first["change"]["added_source_ids"] == ["101"]
    saved = root / "rubin-watch" / (oid + ".json")
    original_bytes = saved.read_bytes()
    rows = []
    assert run()["status"] == "no_rows"
    assert saved.read_bytes() == original_bytes
    rows = [source("171141214493999119")]
    assert run()["status"] == "no_rows"
    assert saved.read_bytes() == original_bytes
    rows = None
    assert run()["status"] == "unavailable"
    assert saved.read_bytes() == original_bytes

    rows = [source(oid, **{"r:timeWithdrawnMjdTai": 60002.0})]
    withdrawn = run()
    assert withdrawn["change"]["withdrawn_source_ids"] == ["101"]
    assert withdrawn["review"]["quality_detections"] == 0
    rows = [source(oid)]
    assert run()["status"] == "unchanged"
    assert read(saved)["sources"][0]["r:timeWithdrawnMjdTai"] == 60002.0
    assert sent == [oid] * 6


def test_watch_rotation_advances_even_on_failure(tmp_path, monkeypatch):
    watch = tmp_path / "watch-list.json"
    watch.write_text('["30", "10", "20"]', encoding="utf-8")
    seen = []

    def request(method, url, **kwargs):
        if url.endswith("/tags"):
            return Reply([])
        seen.append(kwargs["json"]["diaObjectId"])
        raise requests.Timeout("fake timeout")

    monkeypatch.setattr(live.requests, "request", request)
    root = tmp_path / "runs"
    for _ in range(4):
        live.main(["--root", str(root), "--watch-list", str(watch), "--watch-limit", "1"])
    assert seen == ["10", "20", "30", "10"]


def test_watch_only_skips_tag_services_and_surfaces_concurrent_run(tmp_path, monkeypatch):
    watch = tmp_path / "watch-list.json"
    watch.write_text('["10"]', encoding="utf-8")
    root = tmp_path / "runs"

    def request(method, url, **kwargs):
        assert url == live.BASE + "sources"
        assert kwargs["allow_redirects"] is False
        return Reply([source("10")])

    monkeypatch.setattr(live.requests, "request", request)
    args = ["--root", str(root), "--watch-list", str(watch), "--watch-only"]
    live.main(args)
    first, = root.glob("v2-live-*")
    assert read(first / "manifest.json")["watch"]["state"] == "checked"

    monkeypatch.setattr(live.requests, "request", lambda *a, **k: pytest.fail("unexpected network request"))
    with live.exclusive(root / "rubin-watch.lock"):
        live.main(args)
    second, = set(root.glob("v2-live-*")) - {first}
    assert read(second / "watch.json")["state"] == "unavailable"
    assert read(second / "watch.json")["attempted"] == 0


@pytest.mark.parametrize("invalid", [["AS-049"], ["1,2"], ["1/../2"], ["--123"], [1], ["00"], ["-1"], ["9223372036854775808"]])
def test_watch_rejects_unsafe_or_noncanonical_public_ids_before_any_request(tmp_path, monkeypatch, invalid):
    watch = tmp_path / "watch-list.json"
    watch.write_text(json.dumps(invalid), encoding="utf-8")
    monkeypatch.setattr(live.requests, "request", lambda *a, **k: pytest.fail("unexpected network request"))
    root = tmp_path / "runs"
    with pytest.raises(SystemExit) as raised:
        live.main(["--root", str(root), "--watch-list", str(watch)])
    assert raised.value.code == 2
    assert not root.exists()
