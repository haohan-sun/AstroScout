"""Provider-specific numerical features from verified archived or live raw responses.

Gaia and PS1 use 5-arcsec positional matches; nearest does not prove a physical
counterpart. FITS diagnostics describe pixels, not confirmed transient types.
"""
from __future__ import annotations
import csv,io,json,hashlib,math
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from astropy.io import fits
from .aea_providers import acquire,request_spec
from .aea_runtime import EvidenceResult

ACTIONS=("gaia","ps1","difference_stamp")
SIZES=(10,9,8)
def number(v):
    try:
        x=float(v)
        return x if np.isfinite(x) and x>-900 else np.nan
    except (ValueError,TypeError):return np.nan
def sep(ra,dec,x,y):
    if not np.isfinite([ra,dec,x,y]).all():return np.inf
    dra=((x-ra+180)%360-180)*np.cos(np.deg2rad(dec))
    return 3600*np.hypot(dra,y-dec)
def catalog_features(rows,action,ra,dec):
    keys=("ra","dec") if action=="gaia" else ("ramean","decmean")
    z=[(sep(ra,dec,number(r.get(keys[0])),number(r.get(keys[1]))),r) for r in rows]
    z=sorted([(d,r) for d,r in z if d<=5.05],key=lambda t:t[0])
    size=SIZES[ACTIONS.index(action)]
    if not z:return np.array([0.]+[np.nan]*(size-1),np.float32)
    d,r=z[0]
    if action=="gaia":
        a=[number(r.get(k)) for k in ("parallax","parallax_error","pmra","pmdec","phot_g_mean_mag","bp_rp")]
        pl,err,pmra,pmdec,g,bp=a
        return np.array([np.log1p(len(z)),d,pl,err,pl/err if err>0 else np.nan,pmra,pmdec,g,bp,np.hypot(pmra,pmdec)],np.float32)
    a=[number(r.get(k)) for k in ("gmeanpsfmag","rmeanpsfmag","imeanpsfmag","zmeanpsfmag","ymeanpsfmag")]
    g,rmag,i,zmag,y=a
    return np.array([np.log1p(len(z)),d,g,rmag,i,zmag,y,g-rmag,rmag-i],np.float32)

def features(action,raw,ra,dec):
    if action=="gaia":
        root=ET.fromstring(raw);table=root.find(".//{*}TABLE")
        if table is None:raise ValueError("missing table")
        names=[f.get("name","").lower() for f in table.findall("{*}FIELD")]
        rows=[dict(zip(names,[v.text for v in r.findall("{*}TD")])) for r in table.findall(".//{*}TR")]
        return catalog_features(rows,action,ra,dec)
    if action=="ps1":
        rows=[{k.lower():v for k,v in r.items()} for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))]
        return catalog_features(rows,action,ra,dec)
    if action=="difference_stamp":
        with fits.open(io.BytesIO(raw),memmap=False) as h:x=np.asarray(h[0].data,dtype=float).squeeze()
        yy,xx=np.indices(x.shape);cx=(x.shape[1]-1)/2;cy=(x.shape[0]-1)/2;rr=np.hypot(xx-cx,yy-cy)
        bg=x[(rr>min(x.shape)/4)&np.isfinite(x)];med=np.median(bg);mad=1.4826*np.median(np.abs(bg-med))
        if not np.isfinite(mad) or mad<=0:raise ValueError("invalid image noise")
        v=(x-med)/mad;core=(rr<=4)&np.isfinite(v);cv=v[core];w=np.clip(cv,0,None);sw=w.sum()
        if sw>0:
            dx=np.dot(w,xx[core]-cx)/sw;dy=np.dot(w,yy[core]-cy)/sw
            rms=np.sqrt(np.dot(w,(xx[core]-cx-dx)**2+(yy[core]-cy-dy)**2)/sw)
            offset=np.hypot(dx,dy)
        else:rms=offset=np.nan
        return np.array([np.isfinite(x).mean(),cv.max(),cv.min(),np.log1p(sw),np.log1p(np.clip(-cv,0,None).sum()),offset,rms,np.mean(cv>3)],np.float32)
    raise ValueError("unknown action")

def fetch_features(cache,action,obj,timeout=12):
    rec=acquire(Path(cache),action,obj["oid"],obj["ra"],obj["dec"],obj["first_candid"],timeout=timeout)
    if rec["status"]=="failed":return EvidenceResult("failed",detail=rec.get("error","")),rec
    method,url,params=request_spec(action,obj["oid"],obj["ra"],obj["dec"],obj["first_candid"])
    key=hashlib.sha256(json.dumps([method,url,params],sort_keys=True).encode()).hexdigest()
    raw=(Path(cache)/(key+".raw")).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=rec["sha256"]:raise ValueError("cache hash mismatch")
    try:
        x=features(action,raw,obj["ra"],obj["dec"])
        if x.shape!=(SIZES[ACTIONS.index(action)],):raise ValueError("feature schema")
        return EvidenceResult("ok",x,provenance=url,detail=rec["status"]),rec
    except Exception as e:
        return EvidenceResult("failed",detail=str(e)),{**rec,"status":"failed","error":str(e)}
