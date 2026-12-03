"""Public Fink and authenticated, read-only IAU Transient Name Server clients."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlencode

from .transport import ProviderError, read
from .ztf import validate_position


FINK_BASE = "https://api.ztf.fink-portal.org/api/v1"
TNS_BASE = "https://www.wis-tns.org/api/get"
JsonRow = dict[str, Any]


def _json(content: bytes) -> Any:
    try:
        return json.loads(content)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProviderError("Archive did not return valid JSON") from exc


def _rows(data: Any) -> list[JsonRow]:
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ProviderError("Archive did not return the expected list of records")
    return data


def _fink(endpoint: str, payload: JsonRow, timeout: float) -> bytes:
    return read(
        f"{FINK_BASE}/{endpoint}",
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )


def _check_ztf_id(object_id: str) -> None:
    if re.fullmatch(r"ZTF[0-9]{2}[a-z]{7}", object_id) is None:
        raise ValueError("Expected a ZTF alert object identifier, e.g. ZTF23aaklqou")


def fink_object(object_id: str, *, timeout: float = 30) -> list[JsonRow]:
    """Retrieve all publicly brokered detections for a ZTF alert object."""
    _check_ztf_id(object_id)
    payload = {
        "objectId": object_id,
        "output-format": "json",
        "columns": "i:objectId,i:candid,i:jd,i:magpsf,i:sigmapsf,i:fid,i:ra,i:dec,i:rb",
    }
    return _rows(_json(_fink("objects", payload, timeout)))


def fink_cone(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float,
    *,
    start_utc: str | None = None,
    window_days: float | None = None,
    timeout: float = 30,
) -> list[JsonRow]:
    """Retrieve Fink ZTF objects near the given sky position.

    When provided, start_utc and window_days restrict the first detection of an
    object. For full light curves query the returned object IDs via fink_object.
    """
    validate_position(ra_deg, dec_deg)
    if not 0 < radius_arcsec <= 18_000:
        raise ValueError("Fink cone radius must be within (0, 18000] arcseconds")
    payload = {
        "ra": str(ra_deg),
        "dec": str(dec_deg),
        "radius": str(radius_arcsec),
        "output-format": "json",
    }
    if (start_utc is None) != (window_days is None):
        raise ValueError("start_utc and window_days must be supplied together")
    if window_days is not None:
        if not math.isfinite(window_days) or window_days <= 0:
            raise ValueError("Expected positive finite window_days")
        payload.update(startdate=start_utc, window=window_days)
    return _rows(_json(_fink("conesearch", payload, timeout)))


def fink_cutout(
    object_id: str,
    kind: Literal["Science", "Template", "Difference"],
    *,
    candid: int | None = None,
    timeout: float = 30,
) -> bytes:
    """Fetch original stamp FITS bytes. The broker may omit a celestial WCS."""
    _check_ztf_id(object_id)
    if kind not in {"Science", "Template", "Difference"}:
        raise ValueError("Unknown ZTF cutout kind")
    payload = {"objectId": object_id, "kind": kind, "output-format": "FITS"}
    if candid is not None:
        if type(candid) is not int or candid <= 0:
            raise ValueError("Expected a positive ZTF candidate identifier")
        payload["candid"] = str(candid)
    content = _fink("cutouts", payload, timeout)
    if not content.startswith(b"SIMPLE  ="):
        raise ProviderError("Fink cutouts did not return a FITS file")
    return content


@dataclass(frozen=True, slots=True)
class TNSConfig:
    bot_id: int
    bot_name: str
    api_key: str = field(repr=False)

    def __post_init__(self) -> None:
        if self.bot_id <= 0 or not self.bot_name.strip() or not self.api_key.strip():
            raise ValueError("TNS requires a positive bot ID, registered name, and API key")

    @classmethod
    def from_env(cls) -> TNSConfig:
        fields = [os.environ.get(k, "") for k in ("TNS_BOT_ID", "TNS_BOT_NAME", "TNS_API_KEY")]
        if not all(fields):
            raise ProviderError("TNS credentials are missing: set TNS_BOT_ID, TNS_BOT_NAME, and TNS_API_KEY")
        try:
            return cls(int(fields[0]), fields[1], fields[2])
        except ValueError as exc:
            raise ProviderError("Invalid TNS credentials; verify the configured bot ID and fields") from exc


def _tns(endpoint: str, payload: JsonRow, config: TNSConfig | None, timeout: float) -> Any:
    config = config if config is not None else TNSConfig.from_env()
    body = urlencode({"api_key": config.api_key, "data": json.dumps(payload)}).encode("ascii")
    marker = json.dumps({"tns_id": config.bot_id, "type": "bot", "name": config.bot_name}, ensure_ascii=True)
    response = read(
        f"{TNS_BASE}/{endpoint}",
        body=body,
        headers={"User-Agent": f"tns_marker{marker}", "Content-Type": "application/x-www-form-urlencoded"},
        timeout=timeout,
    )
    decoded = _json(response)
    if not isinstance(decoded, dict) or str(decoded.get("id_code")) != "200":
        raise ProviderError("TNS did not return a successful search/object response")
    if endpoint == "search":
        from .tns import search_reply
        try:
            return search_reply(decoded)
        except ValueError as exc:
            raise ProviderError("Invalid TNS search reply") from exc
    data = decoded.get("data")
    if not isinstance(data, dict) or "reply" not in data:
        raise ProviderError("TNS response is missing its reply")
    return data["reply"]


def tns_cone(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float,
    *,
    config: TNSConfig | None = None,
    timeout: float = 30,
) -> list[JsonRow]:
    """Cross-match a celestial position with TNS records accessible to the bot."""
    validate_position(ra_deg, dec_deg)
    if not math.isfinite(radius_arcsec) or radius_arcsec <= 0:
        raise ValueError("TNS cone radius must be positive and finite")
    payload = {
        "ra": str(ra_deg),
        "dec": str(dec_deg),
        "radius": str(radius_arcsec),
        "units": "arcsec",
    }
    return _rows(_tns("search", payload, config, timeout))


def tns_object(
    designation: str, *, config: TNSConfig | None = None, timeout: float = 30
) -> JsonRow:
    """Retrieve a TNS record by designation, such as 2023ixf."""
    match = re.fullmatch(r"(?:SN\s*|AT\s*)?([0-9]{4}[a-z]+)", designation.strip())
    if match is None:
        raise ValueError("Expected a TNS designation such as 2023ixf")
    data = _tns(
        "object", {"objname": match[1], "photometry": "0", "spectra": "0"}, config, timeout
    )
    if not isinstance(data, dict):
        raise ProviderError("TNS object endpoint did not return an object")
    return data

