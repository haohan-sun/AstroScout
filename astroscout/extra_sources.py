"""Optional independent broker and public catalogue adapters.

A broker mirror is not independent photometry; credentials are read only from
the environment. Empty catalog results are cone-query results, not coverage.
"""
from __future__ import annotations
import hashlib
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from .data import scientific_lookup as sl

LASAIR="https://api.lasair.lsst.ac.uk/api/object/"
DATALAB="https://datalab.noirlab.edu/tap/sync"
GAIA_MIRROR="https://gaia.aip.de/tap/sync"

def exact_id(value):
    if type(value) not in (int,str) or not str(value).isdigit():
        raise ValueError("exact source identifier required")
    return str(value)

def lasair_rubin(oid,rows,session=None,token=None):
    import requests
    token=token or os.environ.get("LASAIR_RUBIN_TOKEN")
    if not token:
        return {"state":"not_configured","source_url":LASAIR}
    if not re.fullmatch(r"\d{12,24}",str(oid)):
        raise ValueError("invalid Rubin object ID")
    try:
        response=(session or requests).post(LASAIR,headers={"Authorization":"Token "+token},
            data={"objectId":str(oid),"lasair_added":"true"},timeout=(6,20),allow_redirects=False)
        if response.status_code in (401,403):
            return {"state":"permission_required","source_url":LASAIR}
        if response.status_code==429:
            return {"state":"rate_limited","source_url":LASAIR}
        response.raise_for_status()
        data=response.json()
        if not isinstance(data,dict) or exact_id(data.get("objectId",data.get("diaObjectId")))!=str(oid):
            raise ValueError("broker object mismatch")
        candidates=data.get("candidates")
        if not isinstance(candidates,list):
            raise ValueError("missing source list")
        remote={}
        duplicates=set()
        for x in candidates:
            if not isinstance(x,dict):
                continue
            source=x.get("diaSourceId",x.get("candid"))
            if source is not None:
                sid=exact_id(source)
                if sid in remote and any(remote[sid].get(k,remote[sid].get("r:"+k))!=x.get(k,x.get("r:"+k))
                                         for k in ("psfFlux","psfFluxErr","midpointMjdTai")):
                    duplicates.add(sid)
                remote[sid]=x
        expected={exact_id(x["r:diaSourceId"]):x for x in rows}
        shared=set(expected)&set(remote)
        if not shared:
            return {"state":"incomplete","source_url":LASAIR,"reason":"no_exact_shared_source_ids",
                    "remote_sources":len(remote)}
        conflicts=[{"source_id":sid,"field":"duplicate_source"} for sid in sorted(duplicates & shared)]
        compared=set()
        for sid in shared:
            a,b=expected[sid],remote[sid]
            for key in ("psfFlux","psfFluxErr","midpointMjdTai"):
                v=b.get(key,b.get("r:"+key))
                if v is not None and a.get("r:"+key) is not None:
                    if isinstance(v,bool) or isinstance(a["r:"+key],bool) or not all(math.isfinite(float(z)) for z in (v,a["r:"+key])):
                        conflicts.append({"source_id":sid,"field":key,"reason":"nonfinite_or_boolean"})
                        continue
                    compared.add((sid,key))
                    delta=abs(float(v)-float(a["r:"+key]))
                    tolerance=1e-6 if key=="midpointMjdTai" else max(.001,abs(float(v))*.001)
                    if delta>tolerance:
                        conflicts.append({"source_id":sid,"field":key})
        return {"state":"complete" if shared==set(expected) and not conflicts and all((sid,key) in compared for sid in expected for key in ("psfFlux","psfFluxErr","midpointMjdTai")) else "incomplete",
                "source_url":LASAIR,"shared_source_ids":sorted(shared),"expected_sources":len(expected),
                "remote_sources":len(remote),"compared_fields":len(compared),"conflicts":conflicts,"response_sha256":hashlib.sha256(response.content).hexdigest(),
                "scope":"independent broker crosscheck of same survey alerts"}
    except Exception as exc:
        return {"state":"unavailable","source_url":LASAIR,"error":type(exc).__name__}

def extra_catalogs(ra,dec):
    specs={
        "gcvs":(sl.VIZIER,'"B/gcvs/gcvs"',"*","RAJ2000","DEJ2000","vizier_gcvs"),
        "legacy_dr10":(DATALAB,"ls_dr10.tractor","ra,dec,type,flux_g,flux_r,flux_z","ra","dec","noirlab_legacy_dr10"),
        "allwise":(sl.VIZIER,'"II/328/allwise"',"*","RAJ2000","DEJ2000","vizier_allwise"),
        "twomass":(sl.VIZIER,'"II/246/out"',"*","RAJ2000","DEJ2000","vizier_2mass"),
    }
    def get(item):
        key,(url,table,cols,x,y,provider)=item
        try:
            return key,[sl.tap(url,sl.adql(ra,dec,5,table,cols,x,y),provider)]
        except Exception as exc:
            return key,[{"state":"unavailable","error":type(exc).__name__,"provider":provider,"source_url":url}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(get,specs.items()))
