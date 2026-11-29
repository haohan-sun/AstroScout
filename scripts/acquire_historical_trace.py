"""Retrospective public ZTF cohort and bounded provider measurements.
No secrets, no new discoveries, no TNS report submission. Labels are kept
separate from causal observation features. This is a sampled cohort, not
a complete alert stream.
"""
import csv,io,json,hashlib,re,zipfile,time,random,statistics,os
from pathlib import Path
from datetime import datetime,timedelta,timezone
from concurrent.futures import ThreadPoolExecutor
import requests
from astropy.time import Time
from astroscout.data import scientific_lookup as q
UTC=timezone.utc
START=datetime(2025,11,1,tzinfo=UTC)
END=START+timedelta(days=21)
TAP="https://tap.alerce.online/tap/sync"
TNS="https://www.wis-tns.org/sites/default/files/tns_public_objects/tns_public_objects.csv.zip"
OUT=Path("trace-acquisition")
OUT.mkdir(exist_ok=True)
LOG=[]
def save(name,obj):
 (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
def fetch(url,params=None,headers=None,timeout=25):
 t=time.monotonic(); row={"url":url,"params":params,"started_utc":datetime.now(UTC).isoformat()}
 try:
  r=requests.get(url,params=params,headers=headers,timeout=(6,timeout))
  row.update(status=r.status_code,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest())
  r.raise_for_status()
  return r.content
 except Exception as e:
  row["error"]=type(e).__name__
  raise
 finally:
  row["seconds"]=time.monotonic()-t; LOG.append(row)
def tap(sql):
 raw=fetch(TAP,{"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"csv","QUERY":sql},timeout=45)
 reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
 if not reader.fieldnames or not {"oid"}.issubset(reader.fieldnames):raise ValueError("invalid TAP schema")
 return list(reader)
def parse_time(s):
 try:return datetime.fromisoformat(s.replace("Z","+00:00")).replace(tzinfo=UTC)
 except (ValueError,AttributeError):return None
def labels():
 raw=fetch(TNS,headers={"User-Agent":'tns_marker{"tns_id":0,"type":"guest","name":"AstroScout"}'},timeout=50)
 z=zipfile.ZipFile(io.BytesIO(raw))
 with z.open(next(n for n in z.namelist() if n.endswith(".csv"))) as f:
  stream=io.TextIOWrapper(f,encoding="utf-8-sig",newline="")
  epoch=stream.readline().strip()
  rd=csv.DictReader(stream)
  print("TNS columns",rd.fieldnames,"epoch",epoch)
  candidates={}
  for row in rd:
   report=parse_time(row.get("time_received"))
   if not report or not START<=report<END:continue
   if not (row.get("type") or "").startswith("SN"):continue
   for oid in sorted(set(re.findall(r"ZTF[0-9]{2}[a-z]{7}",row.get("internal_names","")))):
    if oid in candidates:continue
    candidates[oid]={"oid":oid,"name":row.get("name"),"type":row.get("type"),"report_utc":report.isoformat(),"discovery_utc":row.get("discoverydate"),"time_field":"time_received"}
  print("TNS labeled pool",len(candidates))
  return sorted(candidates.values(),key=lambda r:hashlib.sha256(r["oid"].encode()).hexdigest())[:100],epoch
def background():
 rows=[]
 for i in range(21):
  lo=Time(START+timedelta(days=i)).mjd
  try:
   # Fixed per-day public first-detection cohort; no future classification filter.
   data=tap(f"SELECT TOP 150 oid,firstmjd FROM ztf.object WHERE firstmjd >= {lo} AND firstmjd < {lo+1} ORDER BY firstmjd,oid")
   data.sort(key=lambda r:hashlib.sha256(r["oid"].encode()).hexdigest())
   rows.extend(data[:16]);print("background day",i,"returned",len(data),"sampled",min(16,len(data)),flush=True)
  except Exception as e:print("background day failed",i,type(e).__name__,flush=True)
 return sorted(set(r["oid"] for r in rows))
def histories(ids):
 rows=[]
 lo,hi=Time(START).mjd,Time(END).mjd
 for i in range(0,len(ids),12):
  chunk=ids[i:i+12]
  if not all(re.fullmatch(r"ZTF[0-9]{2}[a-z]{7}",x) for x in chunk):raise ValueError("bad identifier")
  quoted=",".join("'"+x+"'" for x in chunk)
  sql=f"SELECT TOP 30000 oid,candid,mjd,fid,magpsf,sigmapsf,rb,drb,isdiffpos,ra,dec FROM ztf.detection WHERE oid IN ({quoted}) AND mjd >= {lo} AND mjd < {hi} ORDER BY mjd,candid"
  try:
   data=tap(sql)
   if len(data)>=30000:raise ValueError("truncated detection query")
   rows.extend(data);print("history chunk",i,len(data),flush=True)
  except Exception as e:
   print("history chunk failed",i,type(e).__name__,flush=True)
 return rows
def probes():
 # Public known supernova coordinates, never private candidates.
 points=[(210.9107,54.3117),(148.8882,69.0653),(10.6847,41.269)]
 results=[]
 for k,(ra,dec) in enumerate(points):
  tasks=[
   ("TNS",lambda:q.tns_web(ra,dec)),
   ("Gaia",lambda:q.tap(q.GAIA,q.adql(ra,dec,5,"gaiadr3.gaia_source","source_id,ra,dec","ra","dec"),"gaia")),
   ("SIMBAD",lambda:q.tap(q.SIMBAD,q.adql(ra,dec,5,"basic","main_id,ra,dec,otype","ra","dec"),"simbad")),
   ("NED",lambda:q.tap(q.NED,q.adql(ra,dec,5,"objdir","ra,dec","ra","dec"),"ned")),
   ("Pan-STARRS",lambda:q.panstarrs(ra,dec,5)),
   ("SkyBoT",lambda:q.skybot(ra,dec,2460085.5,"500"))]
  def one(pair):
   name,fn=pair;t=time.monotonic();start=datetime.now(UTC).isoformat()
   try:
    r=fn();return {"probe":k,"provider":name,"started_utc":start,"seconds":time.monotonic()-t,"state":r.get("state"),"error":r.get("error"),"source_url":r.get("source_url")}
   except Exception as e:return {"probe":k,"provider":name,"started_utc":start,"seconds":time.monotonic()-t,"state":"unavailable","error":type(e).__name__}
  with ThreadPoolExecutor(max_workers=6) as pool:results.extend(pool.map(one,tasks))
  save("provider-probes.json",results)
  print("probe",k,[(x["provider"],x["state"],round(x["seconds"],2),x["error"]) for x in results if x["probe"]==k],flush=True)
 return results
if __name__=="__main__":
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(max_workers=2) as pool:
  pf=pool.submit(probes)
  try:lab,epoch=labels()
  except Exception as e:lab,epoch=[],None;print("TNS archive failed",type(e).__name__,flush=True)
  save("labels.json",lab)
  bg=background()
  save("sampled-background.json",bg)
  ids=sorted(set(bg)|{x["oid"] for x in lab})
  rows=histories(ids)
  with (OUT/"observations.csv").open("w",newline="",encoding="utf-8") as f:
   fields=["oid","candid","mjd","fid","magpsf","sigmapsf","rb","drb","isdiffpos","ra","dec"]
   w=csv.DictWriter(f,fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
  matched=set(x["oid"] for x in rows)&{x["oid"] for x in lab}
  save("manifest.json",{"start":START.isoformat(),"end":END.isoformat(),"scope":"retrospective positive-enriched sampled cohort; first 150 newly observed objects per day then 16 hash sampled; NOT complete stream","time_basis":"observation MJD, not original alert delivery","tns_snapshot_epoch":epoch,"tns_labels":len(lab),"matched_labels":len(matched),"sampled_background":len(bg),"objects_with_observations":len(set(x["oid"] for x in rows)),"observations":len(rows),"status":"acquired" if len(matched)>=30 else "insufficient_labels","files":{"observations.csv":hashlib.sha256((OUT/"observations.csv").read_bytes()).hexdigest(),"labels.json":hashlib.sha256((OUT/"labels.json").read_bytes()).hexdigest()},"requests":LOG})
  print("ACQUISITION",len(rows),"rows",len(matched),"matched labels",flush=True)
  pf.result()
