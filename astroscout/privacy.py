"""Explicit, exact-record egress permission for private XMO coordinates."""
from datetime import datetime,timezone
from .candidate_review import instant
from .data import scientific_lookup as sl
from urllib.parse import urlsplit

def destinations(task):
    if task=="tns":
        return {"www.wis-tns.org"}
    if task=="catalogs":
        return {urlsplit(x).hostname for x in (sl.GAIA,sl.VIZIER,sl.SIMBAD,sl.SIMBAD_MIRROR,sl.NED,sl.PS1)}
    return set()

def permitted(policy,row,ra,dec,task,now=None):
    if not isinstance(policy,dict) or policy.get("schema")!="astroscout-xmo-egress-v1":
        return False
    expected=destinations(task)
    if not expected:return False
    now=now or datetime.now(timezone.utc)
    grants=policy.get("grants")
    if not isinstance(grants,list):return False
    for g in grants:
        if not isinstance(g,dict):continue
        try:
            if (g["alias"]!=row["AS_alias"] or g["object_id"]!=row["object_id"] or
                g["survey"]!=row["survey"] or type(g["ra_deg"]) not in (float,int) or
                type(g["dec_deg"]) not in (float,int) or g["ra_deg"]!=ra or g["dec_deg"]!=dec or
                instant(g["expires_utc"])<=now or not isinstance(g.get("destinations"),list) or
                not isinstance(g.get("tasks"),list) or task not in g["tasks"]):
                continue
            if expected<=set(g["destinations"]):return True
        except (TypeError,ValueError,KeyError,AttributeError):continue
    return False
