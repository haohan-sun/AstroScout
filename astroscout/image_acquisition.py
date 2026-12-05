"""Bounded acquisition of new public native images with durable source receipts."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json,re
from .review_agent import atomic
from .data import xingming
from . import sungrazer

def acquire_xmo(root,*,days=7,pages=12,count=12,mib=100,projects=("HMT","PSP","NEXT"),today=None,web=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    dest=root/"frames";dest.mkdir(exist_ok=True)
    p=root/"source_receipts.json"
    prior=json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    inv=xingming.discover(projects,days,pages,200,web=web,today=today)
    todo=[];reused=0
    for r in inv["files"]:
        old=prior.get(r["url"])
        if old and old.get("state")=="downloaded":
            f=Path(old["path"])
            if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==old["sha256"]:
                reused+=1;continue
        todo.append(r)
    downloads=xingming.download(dict(inv,files=todo),dest,count=count,max_mib=mib,web=web)
    for r in downloads:
        prior[r["url"]]=r
    atomic(p,prior)
    return {"state":"acquired","files_discovered":len(inv["files"]),"new_downloads":sum(r["state"]=="downloaded" for r in downloads),
            "reused":reused,"remaining_unattempted":max(0,len(todo)-len(downloads)),
            "coverage_limited":bool(inv["budget_exhausted"] or inv["no_verified_entry"] or len(todo)>len(downloads) or any(r["state"]!="ok" for r in inv["requests"]) or any(r["state"]!="downloaded" for r in downloads)),
            "requests":inv["requests"],"downloads":downloads,"frames_root":str(dest)}

def acquire_corona(root,day,limit=6):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    result={}
    for camera in sungrazer.INSTRUMENTS:
        folder=root/camera;folder.mkdir(exist_ok=True)
        for date in (day,day-timedelta(days=1)):
            try:
                # Keep separate day groups: no false continuity across long gaps.
                tmp=root/"downloads"/camera/date.isoformat()
                rows=sungrazer.download(camera,date.isoformat(),tmp,limit=limit)
                valid=[]
                for r in rows:
                    src=tmp/r["name"];f=sungrazer.load(src,camera)
                    valid.append((src,f))
                # Select the most recent contiguous compatible group.
                groups={}
                for src,f in valid:groups.setdefault(f.group,[]).append((src,f))
                good=[]
                for group in groups.values():
                    group.sort(key=lambda x:x[1].t)
                    runs=[];cur=[]
                    for pair in group:
                        if cur and pair[1].t-cur[-1][1].t>3600:runs.append(cur);cur=[]
                        cur.append(pair)
                    if cur:runs.append(cur)
                    good.extend(runs)
                if not good:raise ValueError("no compatible frames")
                required=4 if camera=="c3" else 5
                usable=[g for g in good if len({f.digest for _,f in g})>=required and len({f.t for _,f in g})>=required]
                if not usable:raise ValueError("no sufficient compatible frame sequence")
                chosen=max(usable,key=lambda g:g[-1][1].t)
                # This directory is a fresh cycle namespace. Do not mix older
                # files from different sequences into the offline batch.
                import shutil
                for src,f in chosen:
                    dest=folder/src.name
                    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=f.digest:raise ValueError("file identity conflict")
                    if not dest.exists():shutil.copy2(src,dest)
                result[camera]={"state":"acquired","day":date.isoformat(),"frames":len(chosen),"receipts":rows};break
            except Exception as exc:
                result[camera]={"state":"unavailable","day":date.isoformat(),"error":type(exc).__name__,"detail":str(exc)[:140]}
    return {"state":"acquired","cameras":result,"coverage_limited":any(x["state"]!="acquired" for x in result.values()),
            "frames_root":str(root)}
