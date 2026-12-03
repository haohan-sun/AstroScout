"""Read-only TNS cone search, explicitly distinguishing failure and no match."""
from __future__ import annotations
import json
import hashlib
import math
import os
from datetime import datetime, timezone
import requests

URL="https://www.wis-tns.org/api/get/search"

def search_reply(payload):
    """Read supported TNS search envelopes without classifying errors as empty."""
    if not isinstance(payload, dict) or str(payload.get("id_code")) != "200":
        raise ValueError("unsuccessful search response")
    data = payload.get("data")
    if isinstance(data, dict):
        data = data.get("reply")
    if not isinstance(data, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("objname"), str)
        or not row["objname"].strip() or not row["objname"].isprintable()
        for row in data
    ):
        raise ValueError("invalid search results")
    return data


def cone_search(ra,dec,radius=10,*,environ=None,post=requests.post):
    if not all(math.isfinite(x) for x in (ra,dec,radius)) or not (0<=ra<360 and -90<=dec<=90 and 0<radius<=60):
        raise ValueError("invalid cone search coordinates or radius")
    env=os.environ if environ is None else environ
    key=env.get("TNS_API_KEY")
    name=env.get("TNS_BOT_NAME")
    ident=env.get("TNS_BOT_ID")
    if not all((key,name,ident)):
        return {"state":"not_configured"}
    try:
        marker="tns_marker"+json.dumps({"tns_id":int(ident),"type":"bot","name":name})
        resp=post(URL,headers={"User-Agent":marker},data={"api_key":key,
            "data":json.dumps({"ra":str(ra),"dec":str(dec),"radius":str(radius),"units":"arcsec"})},
            timeout=(6,18),allow_redirects=False)
        if resp.status_code==429:
            return {"state":"rate_limited"}
        if resp.status_code!=200:
            return {"state":"unavailable","error_type":"unexpected_http_status"}
        payload=resp.json()
        reply=search_reply(payload)
        return {"state":"match" if reply else "no_match","radius_arcsec":radius,
                "checked_utc":datetime.now(timezone.utc).isoformat(),"results":reply,
                "query_ra_deg":ra,"query_dec_deg":dec,
                "sha256":hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest(),
                "scope":"objects visible to configured TNS bot"}
    except Exception as exc:
        # Never expose request details or API keys.
        return {"state":"unavailable","error_type":type(exc).__name__}
