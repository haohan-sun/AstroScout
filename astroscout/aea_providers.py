"""Measured public evidence retrieval with explicit outcomes and verified caches."""
from __future__ import annotations
import csv,hashlib,io,json,math,time
from datetime import datetime,timezone
from pathlib import Path
import requests
import numpy as np
from astropy.io import fits
from xml.etree import ElementTree as ET

def request_spec(action,object_id,ra,dec,candid):
    if not (math.isfinite(ra) and 0<=ra<360 and math.isfinite(dec) and -90<=dec<=90):
        raise ValueError("invalid coordinate")
    if action=="gaia":
        q=f"SELECT TOP 20 source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,bp_rp FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.001388889))"
        return "GET","https://gaia.aip.de/tap/sync",{"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"votable","QUERY":q}
    if action=="ps1":
        return "GET","https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv",{"ra":ra,"dec":dec,"radius":.001388889,"nDetections.gte":2}
    if action=="difference_stamp":
        return "POST","https://api.ztf.fink-portal.org/api/v1/cutouts",{"objectId":object_id,"candid":str(candid),"kind":"Difference","output-format":"FITS"}
    raise ValueError("unknown action")

def parse_response(action,raw):
    if action=="difference_stamp":
        if not raw.startswith(b"SIMPLE  ="):raise ValueError("not FITS")
        with fits.open(io.BytesIO(raw),memmap=False) as h:
            x=np.asarray(h[0].data,dtype=float).squeeze()
        if x.ndim!=2 or not np.isfinite(x).any():raise ValueError("invalid stamp")
        yy,xx=np.indices(x.shape);cx=(x.shape[1]-1)/2;cy=(x.shape[0]-1)/2
        rad=np.hypot(xx-cx,yy-cy);bg=x[(rad>min(x.shape)/4)&np.isfinite(x)]
        if len(bg)<10:raise ValueError("insufficient background")
        med=np.median(bg);sig=1.4826*np.median(np.abs(bg-med))
        core=x[(rad<=4)&np.isfinite(x)]
        if not len(core):raise ValueError("invalid central pixels")
        return {"status":"ok","shape":list(x.shape),"finite_fraction":float(np.isfinite(x).mean()),"background_mad":float(sig),"central_peak_over_mad":float((core.max()-med)/sig) if sig>0 else None}
    if action=="gaia":
        root=ET.fromstring(raw)
        if not root.tag.endswith("VOTABLE"):raise ValueError("not VOTable")
        for e in root.findall(".//{*}INFO"):
            if e.get("name")=="QUERY_STATUS" and e.get("value")!="OK":raise ValueError("Gaia TAP status: "+str(e.get("value"))+" "+str(e.text))
        table=root.find(".//{*}TABLE")
        if table is None:raise ValueError("missing Gaia table")
        fields=[e.get("name","").lower() for e in table.findall("{*}FIELD")]
        if not {"source_id","ra","dec"}<=set(fields):raise ValueError("invalid Gaia schema")
        if table.find(".//{*}TABLEDATA") is None:raise ValueError("unsupported Gaia table encoding")
        n=len(table.findall(".//{*}TR"))
        return {"status":"ok" if n else "no_match","rows":n,"fields":fields}
    if not raw.strip():raise ValueError("empty response without CSV header")
    r=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    fields=set(r.fieldnames or [])
    expected={"source_id","ra","dec"} if action=="gaia" else {"objID","raMean","decMean"}
    if not expected<=fields:raise ValueError("invalid catalog schema")
    a=list(r)
    return {"status":"ok" if a else "no_match","rows":len(a),"fields":list(r.fieldnames)}

def acquire(cache:Path,action,object_id,ra,dec,candid,timeout=15):
    method,url,params=request_spec(action,object_id,ra,dec,candid)
    key=hashlib.sha256(json.dumps([method,url,params],sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True);raw=cache/(key+".raw");meta=cache/(key+".json")
    if raw.exists() and meta.exists():
        m=json.loads(meta.read_text())
        if m["status"] in ("ok","no_match") and hashlib.sha256(raw.read_bytes()).hexdigest()==m["sha256"]:
            return {**m,"cache_hit":True}
    t=time.perf_counter();m={"object_id":object_id,"action":action,"utc":datetime.now(timezone.utc).isoformat(),"method":method,"url":url,"params":params,"cache_hit":False}
    data=None
    try:
        r=requests.request(method,url,params=params if method=="GET" else None,json=params if method=="POST" else None,timeout=(6,timeout))
        data=r.content;m.update(http_status=r.status_code,bytes=len(data),seconds=time.perf_counter()-t)
        r.raise_for_status();m.update(parse_response(action,data),sha256=hashlib.sha256(data).hexdigest())
        tmp=raw.with_suffix(".part");tmp.write_bytes(data);tmp.replace(raw)
    except Exception as e:
        m.update(status="failed",error=type(e).__name__+": "+str(e),seconds=time.perf_counter()-t)
        if data is not None:
            errfile=cache/(key+".error.raw")
            errfile.write_bytes(data[:65536]);m["error_body_sha256"]=hashlib.sha256(data[:65536]).hexdigest()
    meta.write_text(json.dumps(m,indent=2),encoding="utf8")
    return m
