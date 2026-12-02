"""Incremental exact-epoch ephemeris verification.

A result can be reused across observation-set revisions only for an identical
physical query, while its original provider timestamp and expiry are retained.
Transport failures and incomplete responses never become cached negatives.
"""
from datetime import datetime,timezone
import math,re
from pathlib import Path
from . import candidate_review as policy
from .review_agent import atomic,read

TTL_SECONDS=21600
SCHEMA="astroscout-epoch-cache-v1"

def key(ra,dec,jd,observer,radius):
    if not all(type(x) in (float,int) and math.isfinite(x) for x in (ra,dec,jd,radius)):
        raise ValueError("nonfinite epoch query")
    if not (0<=ra<360 and -90<=dec<=90 and 2411320<=jd<=2473540 and 0<radius<=60
            and isinstance(observer,str) and re.fullmatch(r"[A-Za-z0-9]{3}",observer)):
        raise ValueError("invalid epoch query")
    return {"schema":SCHEMA,"provider":"skybot","ra_deg":float(ra),"dec_deg":float(dec),
            "epoch_jd":float(jd),"observer":observer,"radius_arcsec":float(radius)}

def reusable(result,query,now):
    try:
        age=(now-policy.instant(result["checked_utc"])).total_seconds()
        rows=result["results"]
        return (0<=age<=TTL_SECONDS and result["state"] in ("no_match","nearby_objects")
                and isinstance(rows,list) and (bool(rows)==(result["state"]=="nearby_objects"))
                and all(isinstance(r,dict) and r.get("Name") for r in rows)
                and re.fullmatch(r"[0-9a-f]{64}",result["sha256"]) is not None
                and result["epoch_jd"]==query["epoch_jd"] and result["observer"]==query["observer"]
                and result["radius_arcsec"]==query["radius_arcsec"])
    except (KeyError,TypeError,ValueError,AttributeError):
        return False

class EpochCache:
    def __init__(self,root,lookup=None,clock=None):
        self.root=Path(root)
        self.lookup=lookup
        self.clock=clock or (lambda:datetime.now(timezone.utc))
    def query(self,ra,dec,jd,observer,radius=30):
        q=key(ra,dec,jd,observer,radius)
        path=self.root/(policy.digest(q)+".json")
        now=self.clock()
        try:
            entry=read(path)
            if entry.get("query")==q and policy.digest(entry["result"])==entry["digest"] and reusable(entry["result"],q,now):
                return dict(entry["result"],cache_reused=True,query_ra_deg=ra,query_dec_deg=dec)
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            pass
        from .data.scientific_lookup import skybot
        result=(self.lookup or skybot)(ra,dec,jd,observer,radius)
        if reusable(result,q,self.clock()):
            atomic(path,{"query":q,"result":result,"digest":policy.digest(result)})
        elif result.get("state") in ("no_match","nearby_objects"):
            # A purported success without its required provenance is incomplete.
            result={"state":"unavailable","reason":"invalid_epoch_response"}
        return dict(result,cache_reused=False,query_ra_deg=ra,query_dec_deg=dec)
