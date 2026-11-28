"""Collect a bounded, labeled ZTF BTS pilot with Fink alert snapshots.
No BTS peak, type, redshift or other post-event catalog statistic is a feature.
"""
import argparse, collections, concurrent.futures, hashlib, html, json, math, random, re, time, shutil
from pathlib import Path
from datetime import datetime, timezone
import requests

BTS_URL="https://sites.astro.caltech.edu/ztf/bts/explorer.php?f=s&subsample=trans&endpeakmag=25"
FINK_URL="https://api.ztf.fink-portal.org/api/v1/objects"
CLASSES=("SN_Ia","SN_II","SN_Ibc","SLSN","TDE")
COLS="i:objectId,i:candid,i:jd,i:fid,i:magpsf,i:sigmapsf,i:isdiffpos,i:drb,i:rb,i:diffmaglim,i:ra,i:dec,i:distpsnr1,i:sgscore1,i:sgmag1,i:srmag1,i:simag1,i:szmag1,i:distnr,i:magnr"

def class_name(s):
    if s.startswith("SN Ia"):return "SN_Ia"
    if s.startswith(("SN Ib","SN Ic","SN IIb")):return "SN_Ibc"
    if s.startswith("SN II"):return "SN_II"
    if s.startswith("SLSN"):return "SLSN"
    if s.startswith("TDE"):return "TDE"
    return None

def parse_bts(raw,min_year=2020,max_year=2024):
    rows=[]
    for m in re.finditer(r'<tr[^>]*>(.*?)</tr>',raw,re.S):
        cells=[html.unescape(re.sub(r"<[^>]*>","",v)).strip().replace("\xa0"," ") for v in re.findall(r'<td[^>]*>(.*?)</td>',m.group(1),re.S)]
        if len(cells)!=15 or not re.fullmatch(r"ZTF\d{2}[a-z]{7}",cells[0]):continue
        oid,tns=cells[:2];c=class_name(cells[11])
        year=re.search(r"(20\d{2})[a-z]+$",tns)
        if not c or not year:continue
        year=int(year.group(1))
        if not min_year<=year<=max_year:continue
        # Exclude reused older IDs; this is a deliberately restricted pilot.
        if int(oid[3:5])+2000!=year:continue
        if c.startswith("SN") or c=="SLSN":
            if not tns.startswith("SN"):continue
        try:peak=float(cells[4])+58000
        except ValueError:continue
        rows.append(dict(oid=oid,tns=tns,year=year,label=c,bts_type=cells[11],bts_peak_mjd=peak,ra=cells[2],dec=cells[3]))
    # Ambiguous aliases or repeat catalog rows are excluded rather than choosing a label.
    oc=collections.Counter(r["oid"] for r in rows);tc=collections.Counter(r["tns"] for r in rows)
    return [r for r in rows if oc[r["oid"]]==1 and tc[r["tns"]]==1]

def select(rows,per_year,seed):
    groups=collections.defaultdict(list)
    for r in rows:groups[r["year"],r["label"]].append(r)
    rng=random.Random(seed);out=[]
    for (year,c),rs in sorted(groups.items()):
        rs=sorted(rs,key=lambda r:r["oid"]);rng.shuffle(rs)
        out.extend(rs if c in ("TDE","SLSN") else rs[:per_year])
    return sorted(out,key=lambda r:r["oid"])

def fetch(root,rs):
    ids=[r["oid"] for r in rs];key=hashlib.sha256(",".join(ids).encode()).hexdigest()[:16]
    raw=root/"raw"/(key+".json");meta=root/"raw"/(key+".request.json")
    params={"objectId":",".join(ids),"columns":COLS,"withupperlim":"True","output-format":"json"}
    if raw.exists() and meta.exists():
        m=json.loads(meta.read_text())
        if m.get("status")=="ok" and m["sha256"]==hashlib.sha256(raw.read_bytes()).hexdigest() and m["parameters"]==params:return m
    attempts=[]
    for _ in range(2):
        t=time.perf_counter();m={"url":FINK_URL,"parameters":params,"utc":datetime.now(timezone.utc).isoformat()}
        try:
            r=requests.post(FINK_URL,json=params,timeout=(8,55));data=r.content
            m.update(seconds=time.perf_counter()-t,bytes=len(data),http_status=r.status_code)
            r.raise_for_status();a=r.json()
            if not isinstance(a,list) or any(x.get("i:objectId") not in ids for x in a):raise ValueError("unexpected response")
            m.update(status="ok",rows=len(a),sha256=hashlib.sha256(data).hexdigest(),objects_returned=len(set(x["i:objectId"] for x in a)),attempts=attempts)
            tmp=raw.with_suffix(".part");tmp.write_bytes(data);tmp.replace(raw);meta.write_text(json.dumps(m,indent=2))
            print(key,"ok",len(ids),m["objects_returned"],len(a),round(m["seconds"],2),flush=True)
            return m
        except Exception as e:
            m.update(status="failed",seconds=time.perf_counter()-t,error=str(e));attempts.append(m);time.sleep(1)
    meta.write_text(json.dumps({**m,"attempts":attempts},indent=2));print(key,"failed",m["error"],flush=True);return m

def main():
    p=argparse.ArgumentParser();p.add_argument("--bts-snapshot",type=Path,required=True)
    p.add_argument("--root",type=Path,default=Path("datasets/aea/ztf_bts_pilot"))
    p.add_argument("--per-year",type=int,default=18);p.add_argument("--batch",type=int,default=16);p.add_argument("--workers",type=int,default=3);p.add_argument("--seed",type=int,default=20261128)
    p.add_argument("--min-year",type=int,default=2020);p.add_argument("--max-year",type=int,default=2024)
    p.add_argument("--exclude-labels",type=Path)
    p.add_argument("--reuse",type=Path,help="Verified earlier collection; reuse batches and fetch only missing objects")
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True);(a.root/"raw").mkdir(exist_ok=True)
    if not 1<=a.batch<=64 or not 1<=a.workers<=4:raise ValueError("bounded API retrieval")
    raw=a.bts_snapshot.read_bytes();rows=parse_bts(raw.decode("utf8",errors="replace"),a.min_year,a.max_year)
    if a.exclude_labels:
        prev=json.loads(a.exclude_labels.read_text());oids={r["oid"] for r in prev};tns={r["tns"] for r in prev}
        rows=[r for r in rows if r["oid"] not in oids and r["tns"] not in tns]
    sample=select(rows,a.per_year,a.seed)
    (a.root/"labels.json").write_text(json.dumps(sample,indent=2))
    manifest={"bts_url":BTS_URL,"bts_sha256":hashlib.sha256(raw).hexdigest(),"eligible_catalog_rows":len(rows),"selected":len(sample),"seed":a.seed,"label_counts":dict(collections.Counter(r["label"] for r in sample)),"year_counts":dict(collections.Counter(str(r["year"]) for r in sample)),"selection":f"BTS explicit class and matching ZTF ID year, {a.min_year}-{a.max_year}; common classes stratified capped, rare classes all; not representative of alert stream"}
    print("SELECTION",manifest,flush=True)
    reused=[];covered=set();want={r["oid"] for r in sample}
    if a.reuse:
        for f in sorted((a.reuse/"raw").glob("*.request.json")):
            m=json.loads(f.read_text())
            if m.get("status")!="ok":continue
            raw=f.with_name(f.name.replace(".request.json",".json"))
            data=raw.read_bytes()
            if hashlib.sha256(data).hexdigest()!=m["sha256"]:raise ValueError("bad reused cache")
            batch_ids=set(m["parameters"]["objectId"].split(","))
            if not batch_ids<=want:continue
            shutil.copy2(raw,a.root/"raw"/raw.name);shutil.copy2(f,a.root/"raw"/f.name)
            covered.update(x["i:objectId"] for x in json.loads(data));reused.append(m)
    pending=[r for r in sample if r["oid"] not in covered]
    batches=[pending[i:i+a.batch] for i in range(0,len(pending),a.batch)]
    print("REUSE",len(covered),"NEW",len(pending),"BATCHES",len(batches),flush=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:results=list(ex.map(lambda r:fetch(a.root,r),batches))
    manifest["reused_batches"]=len(reused);results=reused+results
    manifest["requests"]=results;manifest["success_batches"]=sum(r["status"]=="ok" for r in results);manifest["request_seconds_sum"]=sum(r["seconds"]+sum(t["seconds"] for t in r.get("attempts",[]) if r["status"]=="ok") for r in results)
    (a.root/"manifest.json").write_text(json.dumps(manifest,indent=2));print("COLLECTED",manifest["success_batches"],len(batches),flush=True)
if __name__=="__main__":main()
