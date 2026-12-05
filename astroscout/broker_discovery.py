"""Bounded, independent public-broker acquisition with explicit scope.
Fink: https://doc.ztf.fink-broker.org/services/search/classsearch/
Lasair: https://lasair.readthedocs.io/en/main/core_functions/rest-api.html
"""
import os
import math
from astropy.time import Time
import requests
from .survey_engine import identifier, records,request_json
from .candidate_review import digest

FINK="https://api.ztf.fink-portal.org/api/v1/latests"
CLASSES=("Unknown","SN candidate","Early SN Ia candidate")
LASAIR="https://lasair-ztf.lsst.ac.uk/api/query/"

def _select(rows,oid_key,jd_key,start,end,limit,provider,**extra):
    lo,hi=Time(start).jd,Time(end).jd
    ids=set();invalid=outside=0
    for row in rows:
        try:
            oid=identifier(row[oid_key],"ztf");jd=float(row[jd_key])
            if not math.isfinite(jd):raise ValueError("nonfinite JD")
        except (KeyError,ValueError,TypeError):invalid+=1;continue
        if lo<=jd<=hi:ids.add(oid)
        else:outside+=1
    receipt={"provider":provider,"rows":len(rows),"objects":len(ids),"invalid":invalid,
             "outside_window":outside,"response_digest":digest(rows),
             "state":"schema_or_window_mismatch" if invalid or outside else "budget_limit" if len(rows)>=limit else "ok",**extra}
    return ids,receipt

def discover_fink_ztf(start,end,limit=50,query=request_json):
    ids=set();receipts=[]
    for cls in CLASSES:
        try:
            rows=records(query("POST",FINK,payload={"class":cls,"n":str(limit),
              "startdate":start.strftime("%Y-%m-%d %H:%M:%S"),"stopdate":end.strftime("%Y-%m-%d %H:%M:%S"),
              "columns":"i:objectId,i:jd","output-format":"json"}))
            found,r=_select(rows,"i:objectId","i:jd",start,end,limit,"fink_ztf",selection_class=cls)
            ids.update(found);receipts.append(r)
        except Exception as exc:receipts.append({"provider":"fink_ztf","selection_class":cls,"state":"unavailable","error":type(exc).__name__})
    return ids,receipts

def discover_lasair(start,end,limit=50,request=requests.post):
    token=os.getenv("LASAIR_TOKEN") or os.getenv("LASAIR_API_TOKEN")
    if not token:return set(),[{"provider":"lasair_ztf","state":"not_configured","reason":"LASAIR_TOKEN absent"}]
    lo,hi=Time(start).jd,Time(end).jd
    try:
        response=request(LASAIR,headers={"Authorization":"Token "+token},data={
            "selected":"objectId,jdmax","tables":"objects","conditions":f"jdmax >= {lo:.9f} AND jdmax <= {hi:.9f}",
            "limit":str(limit)},timeout=(6,18))
        response.raise_for_status();rows=records(response.json())
        ids,r=_select(rows,"objectId","jdmax",start,end,limit,"lasair_ztf")
        return ids,[r]
    except Exception as exc:return set(),[{"provider":"lasair_ztf","state":"unavailable","error":type(exc).__name__}]
