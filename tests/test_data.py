"""Archive providers and data-cache regression coverage, with no network required."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import pytest

from astroscout.data import catalogs, datasets, ztf


def test_ztf_ibe_science_and_reference_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    def read(url: str, **_: object) -> bytes:
        assert parse_qs(urlsplit(url).query)["POS"] == ["210.9107500000,54.3116940000"]
        query = parse_qs(urlsplit(url).query)
        if "/sci?" in url:
            assert query["WHERE"] == ["obsjd >= 2460083.50000000 AND filtercode = 'zg' AND infobits <= 0"]
            return (
                b"field,ccdid,qid,filtercode,imgtypecode,filefracday,obsjd\n"
                b"792,7,2,zg,o,20230519322986,2460083.8229977\n"
            )
        return b"field,ccdid,qid,filtercode\n1571,3,2,zg\n"

    monkeypatch.setattr(ztf, "read", read)
    science, = ztf.search_ztf(210.91075, 54.311694, start_jd=2460083.5, band="zg", max_infobits=0)
    assert science.url.endswith("/sci/2023/0519/322986/ztf_20230519322986_000792_zg_c07_o_q2_sciimg.fits")
    reference, = ztf.search_ztf(210.91075, 54.311694, product="ref")
    assert reference.url.endswith("/ref/001/field001571/zg/ccd03/q2/ztf_001571_zg_c03_q2_refimg.fits")


def test_fink_candid_does_not_lose_integer_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    def read(url: str, *, body: bytes, **_: object) -> bytes:
        assert url.endswith("/cutouts")
        assert json.loads(body)["candid"] == "2329322992515015018"
        return b"SIMPLE  ="

    monkeypatch.setattr(catalogs, "read", read)
    assert catalogs.fink_cutout("ZTF23aaklqou", "Science", candid=2329322992515015018) == b"SIMPLE  ="


def test_tns_authentication_and_read_only_cone(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("TNS_BOT_ID", "TNS_BOT_NAME", "TNS_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(catalogs.ProviderError, match="credentials are missing"):
        catalogs.tns_cone(210.91, 54.31, 3)

    def read(url: str, *, body: bytes, headers: dict[str, str], **_: object) -> bytes:
        assert url.endswith("/api/get/search")
        form = parse_qs(body.decode("ascii"))
        assert form["api_key"] == ["test-key"]
        assert json.loads(form["data"][0])["units"] == "arcsec"
        marker = json.loads(headers["User-Agent"].removeprefix("tns_marker"))
        assert marker == {"tns_id": 20, "type": "bot", "name": "Test"}
        return b'{"id_code":200,"data":{"reply":[{"objname":"2023ixf","prefix":"SN"}]}}'

    config = catalogs.TNSConfig(20, "Test", "test-key")
    assert "test-key" not in repr(config)
    monkeypatch.setattr(catalogs, "read", read)
    assert catalogs.tns_cone(210.91, 54.31, 3, config=config) == [{"objname": "2023ixf", "prefix": "SN"}]


def _manifest(tmp_path: Path, payload: bytes) -> Path:
    files = {}
    for role in ("science", "reference"):
        files[role] = {
            "path": f"pair/{role}.fits",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "urls": ["https://test.invalid/bad", "https://test.invalid/good"],
        }
    truth = {
        "name": "SN 2023ixf",
        "ra_deg": 210.91075,
        "dec_deg": 54.311694,
        "source_url": "https://www.wis-tns.org/object/2023ixf/discovery-cert",
    }
    inventory = {
        "schema_version": 1,
        "dataset_id": "unit-test",
        "fields": [{"id": "field", "instrument": "ZTF", "band": "zg", "truth": truth, "files": files}],
    }
    path = tmp_path / "survey.json"
    path.write_text(json.dumps(inventory), encoding="utf8")
    return path


def test_manifest_rejects_traversal(tmp_path: Path) -> None:
    path = _manifest(tmp_path, b"SIMPLE  =")
    inventory = json.loads(path.read_text(encoding="utf8"))
    inventory["fields"][0]["files"]["science"]["path"] = "../science.fits"
    path.write_text(json.dumps(inventory), encoding="utf8")
    with pytest.raises(ValueError, match="under its manifest folder"):
        datasets.load_manifest(path)


def test_cache_uses_verified_secondary_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"SIMPLE  ="
    manifest = datasets.load_manifest(_manifest(tmp_path, payload))
    calls: list[str] = []

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

    def urlopen(request: Request, **_: object) -> Response:
        url = request.full_url
        calls.append(url)
        return Response(payload if url.endswith("/good") else b"wrongfit!")

    monkeypatch.setattr(datasets, "urlopen", urlopen)
    datasets.fetch(manifest)
    datasets.verify(manifest)
    datasets.fetch(manifest)
    assert len(calls) == 4
    assert not list(tmp_path.rglob("*.part"))
    science = manifest.fields[0].files["science"].path
    science.write_bytes(b"invalid!!")
    with pytest.raises(ValueError, match="lacks a FITS header"):
        datasets.verify(manifest)

