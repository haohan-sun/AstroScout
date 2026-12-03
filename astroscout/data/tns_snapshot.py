"""Official public TNS staged CSVs (credential-free since 2026-11-05).

Daily full snapshot and contiguous hourly deltas. No-match is only as fresh
as the last verified staged file, never real-time clearance.
"""
from __future__ import annotations
import csv
import hashlib
import io
import math
import os
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import requests
from astropy.coordinates import SkyCoord
from astropy import units as u
BASE="https://www.wis-tns.org/sites/default/files/tns_public_objects/"
UTC=timezone.utc
DATE = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"
HEADER = re.compile(rf"({DATE})(?:\s+-\s+({DATE}|\d{{2}}:\d{{2}}:\d{{2}}))?")


def _epochs(header):
    match = HEADER.fullmatch(header.strip())
    if not match:
        raise ValueError("invalid staged epoch")
    start, end = match.groups()
    first = datetime.strptime(start, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    if end is None:
        return [first]
    last = datetime.strptime(end if len(end) > 8 else start[:11] + end,
                             "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    if last <= first:
        raise ValueError("invalid staged interval")
    return [first, last]


def parse_zip(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members=[x for x in z.infolist() if not x.is_dir() and x.filename.lower().endswith(".csv")]
        if len(members)!=1 or members[0].file_size>200*1024*1024:
            raise ValueError("invalid archive")
        with z.open(members[0]) as f, io.TextIOWrapper(f,encoding="utf-8-sig",newline="") as stream:
            epochs=_epochs(stream.readline())
            reader=csv.DictReader(stream)
            fields={x.strip().lower().replace(" ","_"):x for x in reader.fieldnames or []}
            if len(epochs)==2 and not fields:
                return epochs,{},0
            def pick(*keys):
                return next((fields[k] for k in keys if k in fields),None)
            name,ra,dec=pick("name","objname"),pick("ra","ra_deg"),pick("declination","dec","decl","dec_deg")
            prefix=pick("name_prefix","prefix")
            object_id=pick("objid","object_id")
            if not all((name,ra,dec)):raise ValueError("unexpected staged columns")
            rows={}
            skipped=0
            for r in reader:
                designation=(r.get(name) or "").strip()
                if prefix and r.get(prefix) and not designation.startswith(r[prefix]):
                    designation=r[prefix]+" "+designation
                key=((r.get(object_id) or "").strip() if object_id else "")
                if not key:
                    key=re.sub(r"^(at|sn)\s*", "", designation.lower())
                if not key:continue
                try:
                    a,b=float(r[ra]),float(r[dec])
                except (ValueError,TypeError):
                    try:
                        if not re.search(r"[:\s]", (r[ra] or "").strip()):
                            raise ValueError("not explicit sexagesimal RA")
                        c=SkyCoord(r[ra],r[dec],unit=(u.hourangle,u.deg))
                        a,b=float(c.ra.deg),float(c.dec.deg)
                    except Exception:
                        skipped+=1
                        continue
                if not (math.isfinite(a) and math.isfinite(b) and 0<=a<360 and -90<=b<=90):
                    skipped+=1
                    continue
                rows[key]=(designation,a,b)
            return epochs,rows,skipped

def fetch_file(filename):
    url=BASE+filename
    guest=os.environ.get("TNS_GUEST_NAME","").strip()
    if not guest:
        raise ValueError("TNS_GUEST_NAME required for official guest downloads")
    marker="tns_marker"+json.dumps({"tns_id":0,"type":"guest","name":guest},ensure_ascii=True)
    with requests.get(url,timeout=(6,25),stream=True,allow_redirects=False,
                      headers={"User-Agent":marker}) as r:
        if r.status_code!=200:raise RuntimeError("HTTP "+str(r.status_code))
        data=bytearray()
        for chunk in r.iter_content(65536):
            data.extend(chunk)
            if len(data)>40*1024*1024:raise ValueError("archive byte budget exceeded")
    raw=bytes(data)
    epochs,rows,skipped=parse_zip(raw)
    return epochs,rows,{"url":url,"sha256":hashlib.sha256(raw).hexdigest(),"epochs":[x.isoformat() for x in epochs],"rows":len(rows),"unpositioned_or_invalid":skipped}

def _hour_result(hour):
    try:return fetch_file(f"tns_public_objects_{hour:02d}.csv.zip")
    except Exception:return None

@lru_cache(maxsize=1)
def load_snapshot(day_hour):
    """One full catalog per process/hour, then at most 23 hourly files."""
    now=datetime.fromisoformat(day_hour)
    midnight=now.replace(hour=0,minute=0,second=0,microsecond=0)
    epochs,rows,meta=fetch_file("tns_public_objects.csv.zip")
    if len(epochs)!=1 or not (midnight-timedelta(days=1)<=epochs[0]<=now) or len(rows)<10000:
        raise ValueError("stale or incomplete full staged catalog")
    through=epochs[0]
    evidence=[meta]
    # A stale daily file cannot be advanced using only today's hourly deltas.
    if through.date()==midnight.date():
        hours=list(range(max(1,through.hour+1),now.hour+1))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for h,result in zip(hours,pool.map(_hour_result,hours)):
                if result is None:break
                times,delta,m=result
                expected=midnight+timedelta(hours=h)
                if len(times)!=2 or abs((times[0]-through).total_seconds())>1 or abs((times[1]-expected).total_seconds())>1 or times[1]<=through:
                    break
                rows.update(delta)
                evidence.append(m)
                through=times[1]
    return through,rows,evidence

def snapshot_lookup(ra,dec,radius=10,*,clock=None,loader=load_snapshot):
    now=clock or datetime.now(UTC)
    try:
        through,rows,evidence=loader(now.replace(minute=0,second=0,microsecond=0).isoformat())
        target=SkyCoord(ra*u.deg,dec*u.deg)
        matches=[]
        for name,a,b in rows.values():
            if abs(b-dec)>radius/3600:continue
            sep=float(target.separation(SkyCoord(a*u.deg,b*u.deg)).arcsec)
            if sep<=radius:
                matches.append({"designation":name,"ra_deg":a,"dec_deg":b,"separation_arcsec":sep})
        return {"provider":"tns_official_staged_csv","state":"match" if matches else "snapshot_no_match_only",
                "checked_utc":now.isoformat(),"coverage_through_utc":through.isoformat(),
                "age_seconds":max(0,(now-through).total_seconds()),"radius_arcsec":radius,
                "results":sorted(matches,key=lambda x:x["separation_arcsec"]),"records":len(rows),
                "files":evidence,"scope":"public staged objects with usable positions; not real-time clearance"}
    except Exception as e:
        return {"provider":"tns_official_staged_csv","state":"unavailable","checked_utc":now.isoformat(),"error_type":type(e).__name__}
