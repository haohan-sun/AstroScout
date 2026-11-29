"""Second acquisition route: pinned 2023 public TNS-derived archive plus ALeRCE REST.
The window is fixed in advance (2022-11-01 through 2022-11-21).
No use of current class scores to decide which background histories to fetch.
"""
import csv,io,json,hashlib,re,time,random
from datetime import datetime,timedelta,timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from astropy.time import Time
UTC=timezone.utc;START=datetime(2022,11,1,tzinfo=UTC);END=START+timedelta(days=21)
ARCHIVE="https://raw.githubusercontent.com/sbrriver/sift/5d7fcbf95f673db9a68e7109e5b6229c307ca101/only%20sn%20-%20tns_public_objects.csv"
API="https://api.alerce.online/ztf/v1/"
OUT=Path("trace-rest");OUT.mkdir(exist_ok=True)
logs=[]
def dump(p,x):(OUT/p).write_text(json.dumps(x,indent=2)+"\n",encoding="utf-8")
def fetch(url,params=None):
 t=time.monotonic();rlog={"url":url,"params":params,"started_utc":datetime.now(UTC).isoformat()}
 try:
  r=requests.get(url,params=params,timeout=(6,15));rlog.update(status=r.status_code,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest(),retry_after=r.headers.get("Retry-After"))
  r.raise_for_status();return r.content
 except Exception as e:rlog["error"]=type(e).__name__;raise
 finally:rlog["seconds"]=time.monotonic()-t;logs.append(rlog)
def time_parse(s):
 try:return datetime.fromisoformat(s.replace("Z","+00:00")).replace(tzinfo=UTC)
 except (AttributeError,ValueError):return None
raw=fetch(ARCHIVE);archive_hash=hashlib.sha256(raw).hexdigest()
stream=io.StringIO(raw.decode("utf-8-sig"));first=stream.readline()
if "time_received" in first.lower():stream.seek(0)
reader=csv.DictReader(stream);print("archive columns",reader.fieldnames,flush=True)
if not {"time_received","internal_names","name"}.issubset(reader.fieldnames or []):raise ValueError("archive missing report timestamp or alias")
lab={}
for row in reader:
 report=time_parse(row.get("time_received"))
 if not report or not START<=report<END:continue
 typ=row.get("type","")
 if not typ.startswith("SN"):continue
 for oid in sorted(set(re.findall(r"ZTF[0-9]{2}[a-z]{7}",row.get("internal_names","")))):
  lab.setdefault(oid,{"oid":oid,"name":row["name"],"type":typ,"report_utc":report.isoformat(),"time_field":"time_received","discovery_utc":row.get("discoverydate")})
lab=sorted(lab.values(),key=lambda x:hashlib.sha256(x["oid"].encode()).hexdigest())[:80];dump("labels.json",lab);print("labeled",len(lab),flush=True)
bg=[]; daylog=[]
for i in range(21):
 lo=Time(START+timedelta(days=i)).mjd
 try:
  data=json.loads(fetch(API+"objects/",{"firstmjd":[lo,lo+1],"page":1,"page_size":50,"order_by":"firstmjd","order_mode":"ASC"}))
  rr=data["items"]
  rr=[r for r in rr if lo<=float(r["firstmjd"])<lo+1]
  rr.sort(key=lambda r:hashlib.sha256(r["oid"].encode()).hexdigest());bg.extend(r["oid"] for r in rr[:6]);daylog.append({"day":i,"returned":len(rr),"sampled":min(6,len(rr)),"state":"ok"})
 except Exception as e:daylog.append({"day":i,"state":"unavailable","error":type(e).__name__})
 print("day",i,daylog[-1],flush=True)
 time.sleep(.3)
ids=sorted(set(bg)|{r["oid"] for r in lab});dump("sampled-background.json",sorted(set(bg)))
lo,hi=Time(START).mjd,Time(END).mjd
def hist(oid):
 try:
  data=json.loads(fetch(API+"objects/"+oid+"/detections"))
  rr=data["detections"] if isinstance(data,dict) else data
  return [{**r,"oid":oid} for r in rr if lo<=float(r["mjd"])<hi]
 except Exception:return []
rows=[]
with ThreadPoolExecutor(max_workers=3) as pool:
 for i,r in enumerate(pool.map(hist,ids)):
  rows.extend(r)
  if i%20==0:print("history",i,"total rows",len(rows),flush=True)
  time.sleep(.1)
with (OUT/"observations.csv").open("w",newline="",encoding="utf-8") as f:
 fields=["oid","candid","mjd","fid","magpsf","sigmapsf","rb","drb","isdiffpos","ra","dec"]
 w=csv.DictWriter(f,fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
matched=set(x["oid"] for x in rows)&{x["oid"] for x in lab}
dump("manifest.json",{"start":START.isoformat(),"end":END.isoformat(),"scope":"retrospective positive-enriched cohort, six hash sampled among first 50 new objects per day; incomplete stream","time_basis":"observation MJD not delivery time","label_archive":ARCHIVE,"archive_sha256":archive_hash,"tns_labels":len(lab),"matched_labels":len(matched),"sampled_background":len(set(bg)),"objects_with_observations":len(set(x["oid"] for x in rows)),"observations":len(rows),"status":"acquired" if len(matched)>=30 else "insufficient_labels","day_log":daylog,"files":{p:hashlib.sha256((OUT/p).read_bytes()).hexdigest() for p in ("labels.json","observations.csv")},"requests":logs})
print("REST ACQUISITION",len(rows),len(matched),len(set(bg)),flush=True)
