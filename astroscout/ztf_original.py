"""Exact ZTF alert provenance, public IRSA fallback and native packet checks.

Original 63x63 packet cutouts may lack celestial WCS or mask planes. Their
absence never becomes an affirmative image-quality or astrometric clearance.
"""
from __future__ import annotations
import gzip
import hashlib
import io
import math
import os
import re
import tarfile
from urllib.parse import urlencode
from pathlib import Path
from .candidate_review import digest

MAX_PACKET=2*1024*1024
MAX_TAR=64*1024*1024
OID=re.compile(r"ZTF\d{2}[a-z]{7}")

def exact_id(x):
    if type(x) not in (str,int) or not str(x).isdigit():
        raise ValueError("exact decimal identifier required")
    return str(x)

def sep(a,b,x,y):
    return math.hypot(((a-x+180)%360-180)*math.cos(math.radians(y)),b-y)*3600

def bounded_gzip(blob,cap=2*1024*1024):
    if not isinstance(blob,bytes):
        raise ValueError("expected bytes")
    if blob.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as f:
            blob=f.read(cap+1)
    if len(blob)>cap or not blob.startswith(b"SIMPLE"):
        raise ValueError("invalid FITS size or signature")
    return blob

def parse_packet(raw,oid,row):
    from fastavro import reader
    from astropy.io import fits
    from astropy.wcs import WCS
    import numpy as np
    from .ztf_stamp import inspect_difference
    if not OID.fullmatch(oid) or not isinstance(raw,bytes) or not 0<len(raw)<=MAX_PACKET:
        raise ValueError("invalid packet identity or size")
    stream=iter(reader(io.BytesIO(raw)))
    p=next(stream)
    if next(stream,None) is not None:
        raise ValueError("expected one original alert")
    c=p["candidate"]; sid=exact_id(row["candid"])
    if p["objectId"]!=oid or exact_id(p["candid"])!=sid or exact_id(c["candid"])!=sid:
        raise ValueError("packet identity mismatch")
    if exact_id(c["pid"])!=exact_id(row["pid"]):
        raise ValueError("exposure identity mismatch")
    values=[float(z) for z in (c["jd"],row["mjd"],c["ra"],c["dec"],row["ra"],row["dec"],c["magpsf"],row["magpsf"])]
    if not all(math.isfinite(z) for z in values) or not (0<=values[2]<360 and -90<=values[3]<=90 and 0<=values[4]<360 and -90<=values[5]<=90):
        raise ValueError("invalid physical fields")
    if abs(float(c["jd"])-(float(row["mjd"])+2400000.5))>1e-7 or exact_id(c["fid"])!=exact_id(row["fid"]):
        raise ValueError("epoch/filter mismatch")
    if sep(float(c["ra"]),float(c["dec"]),float(row["ra"]),float(row["dec"]))>.3:
        raise ValueError("position mismatch")
    if abs(float(c["magpsf"])-float(row["magpsf"]))>.02:
        raise ValueError("photometry mismatch")
    triplet={}; diagnostics=None; images={}
    for key,kind in (("cutoutScience","Science"),("cutoutTemplate","Template"),("cutoutDifference","Difference")):
        entry=p.get(key)
        if not entry:
            triplet[kind]={"state":"missing"};continue
        data=bounded_gzip(entry["stampData"])
        with fits.open(io.BytesIO(data),memmap=False) as hd:
            image=np.asarray(hd[0].data,float).squeeze()
            if image.ndim!=2 or max(image.shape)>63 or min(image.shape)<21:
                raise ValueError("invalid cutout geometry")
            w=WCS(hd[0].header)
            wcs_ok=False
            if w.has_celestial:
                x,y=w.celestial.world_to_pixel_values(float(c["ra"]),float(c["dec"]))
                wcs_ok=bool(math.isfinite(x) and math.isfinite(y) and
                            0<=x<image.shape[1] and 0<=y<image.shape[0])
            triplet[kind]={"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data),
                           "file":str(entry.get("fileName","")),"wcs_verified":wcs_ok}
            images[kind]=data
            if kind=="Difference":
                width=float(c["fwhm"])
                diagnostics=inspect_difference(image,fwhm_px=width)
    previous=[]
    for h in p.get("prv_candidates") or []:
        if h.get("candid") is not None:
            continue
        try:
            jd=float(h["jd"]); limit=float(h["diffmaglim"]); fid=int(h["fid"]); pid=exact_id(h["pid"])
            if not math.isfinite(jd) or not math.isfinite(limit) or jd>=float(c["jd"]) or not 10<limit<30:
                continue
            previous.append({"jd":jd,"limiting_ab":limit,"fid":fid,"pid":pid,
                             "scope":"prior difference-flux limit in original alert"})
        except (KeyError,TypeError,ValueError):
            continue
    result={"state":"packet_verified","packet_sha256":hashlib.sha256(raw).hexdigest(),
            "source_id":sid,"pid":exact_id(c["pid"]),"schema":p.get("schemavsn"),
            "packet_identity_verified":True,"alert_nbad":c.get("nbad"),
            "alert_fwhm_px":c.get("fwhm"),"triplet":triplet,
            "triplet_complete":all("sha256" in t for t in triplet.values()) and len(triplet)==3,
            "astrometry_verified":triplet.get("Difference",{}).get("wcs_verified",False),
            "mask_verified":False,"previous_limits":previous}
    if diagnostics:
        result.update(diagnostics)
    else:
        result["status"]="unavailable"
    return result,images

def local_packets(root,oid,sid):
    """Only explicitly configured private archive or staging roots are searched."""
    if root is None or not OID.fullmatch(oid) or not sid.isdigit():
        return []
    root=Path(root).resolve()
    matches=[]
    if not root.is_dir():
        return matches
    dirs=[p for p in root.glob("AS-*_"+oid) if p.is_dir() and not p.is_symlink()]
    if (root/oid).is_dir() and not (root/oid).is_symlink():
        dirs.append(root/oid)
    for folder in dirs:
        for p in folder.rglob("*.avro"):
            if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root) and sid in p.name:
                matches.append(p)
    return sorted(set(matches))

def select_exposure(records,row):
    """IRSA science metadata must match the exact PID, not merely sky/epoch."""
    expected=exact_id(row["pid"])
    matches=[]
    for r in records:
        m=r.metadata
        try:
            if exact_id(m["pid"])==expected and abs(float(m["obsjd"])-(float(row["mjd"])+2400000.5))<=1e-5:
                matches.append(r)
        except (KeyError,ValueError,TypeError):
            continue
    if len(matches)!=1:
        return None
    return matches[0]

def bounded_get(url,cap,session=None,*,content_types=None):
    import requests
    session=session or requests
    with session.get(url,timeout=(6,20),stream=True,allow_redirects=False) as resp:
        if resp.status_code in (401,403):
            return "permission_required",None
        if resp.status_code==404:
            return "not_available",None
        if resp.status_code==429:
            return "rate_limited",None
        if resp.status_code!=200:
            return "unavailable",None
        if content_types is not None and resp.headers.get("Content-Type","").split(";")[0].strip().lower() not in content_types:
            return "invalid_content_type",None
        if int(resp.headers.get("Content-Length") or 0)>cap:
            return "budget_limit",None
        data=bytearray()
        for chunk in resp.iter_content(65536):
            data.extend(chunk)
            if len(data)>cap:
                return "budget_limit",None
        return "ok",bytes(data)

def irsa_packet(oid,row):
    from .data.ztf import search_ztf
    jd=float(row["mjd"])+2400000.5
    band={1:"zg",2:"zr",3:"zi"}[int(row["fid"])]
    records=search_ztf(float(row["ra"]),float(row["dec"]),start_jd=jd-.0001,end_jd=jd+.0001,band=band,timeout=20)
    record=select_exposure(records,row)
    if record is None:
        return {"state":"no_exact_exposure","metadata_rows":len(records)},None
    url=record.url.removesuffix("sciimg.fits")+"alerts.tar.gz"
    state,raw=bounded_get(url,MAX_TAR)
    if state!="ok":
        return {"state":state,"source_url":url},None
    sid=exact_id(row["candid"]); matches=[]
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r|gz") as tar:
        for i,entry in enumerate(tar):
            if i>=100000:
                return {"state":"budget_limit","source_url":url},None
            if entry.isfile() and Path(entry.name).name==sid+".avro":
                if not 0<entry.size<=MAX_PACKET:
                    raise ValueError("packet size")
                matches.append(tar.extractfile(entry).read(MAX_PACKET+1))
    if len(matches)!=1:
        return {"state":"packet_not_found" if not matches else "duplicate_packet","source_url":url},None
    return {"state":"retrieved","source_url":url,"archive_sha256":hashlib.sha256(raw).hexdigest()},matches[0]

def alerce_packet(oid,row,*,session=None):
    """Public alert packet only, no coordinates or private alias transmitted."""
    sid=exact_id(row["candid"])
    if not OID.fullmatch(oid):
        raise ValueError("invalid public ZTF object")
    url="https://avro.alerce.online/get_avro?"+urlencode({"oid":oid,"candid":sid})
    state,raw=bounded_get(url,MAX_PACKET,session,content_types={
        "application/octet-stream","application/avro","application/x-avro","application/avro-binary","binary/octet-stream","app/avro+binary"})
    result={"provider":"alerce_original_alert","state":state,"source_url":url}
    if raw is not None:
        if not raw.startswith(b"Obj\x01"):
            return dict(result,state="invalid_avro_signature"),None
        result.update(state="retrieved",bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return result,raw


def acquire(root,work,oid,row,*,remote=True):
    sid=exact_id(row["candid"]); attempts=[]
    work=Path(work); cache=work/"original.avro"
    candidates=([cache] if cache.is_file() else [])+local_packets(root,oid,sid)
    for p in candidates:
        try:
            if p.stat().st_size>MAX_PACKET:
                raise ValueError("packet size")
            raw=p.read_bytes()
            result,images=parse_packet(raw,oid,row)
            result.update(provider="original_alert",source_path=str(p),packet_bytes=len(raw))
            if p==cache:
                from .review_agent import read
                try:
                    meta=read(work/"original-provenance.json")
                except (OSError,ValueError):
                    meta={}
                if isinstance(meta,dict) and meta.get("packet_sha256")==result["packet_sha256"]:
                    result.update({k:meta[k] for k in ("provider","source_url") if k in meta})
                    attempts.extend(meta.get("attempts",[]))
            break
        except Exception as e:
            attempts.append({"provider":"local_avro","state":"invalid_or_unavailable","error":type(e).__name__})
    else:
        if not remote:
            return {"state":"unavailable","attempts":attempts}
        for provider,fetch in (("irsa_original_alert",irsa_packet),("alerce_original_alert",alerce_packet)):
            try:
                a,raw=fetch(oid,row)
                a=dict(a,provider=provider)
                attempts.append(a)
                if raw is None:
                    continue
                result,images=parse_packet(raw,oid,row)
                result.update(provider=provider,source_url=a["source_url"],packet_bytes=len(raw))
                break
            except Exception as e:
                attempts.append({"provider":provider,"state":"invalid_or_unavailable","error":type(e).__name__})
        else:
            return {"state":"rate_limited" if any(a.get("state")=="rate_limited" for a in attempts) else "unavailable",
                    "attempts":attempts}
    work.mkdir(parents=True,exist_ok=True)
    tmp=cache.with_suffix(".tmp");tmp.write_bytes(raw);os.replace(tmp,cache)
    for kind,data in images.items():
        p=work/("original_"+kind.lower()+".fits")
        tmp=p.with_suffix(".tmp");tmp.write_bytes(data);os.replace(tmp,p)
    result["attempts"]=attempts
    from .review_agent import atomic
    atomic(work/"original-provenance.json",{k:result[k] for k in ("packet_sha256","provider","source_url","attempts") if k in result})
    return result
