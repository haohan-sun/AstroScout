"""Bounded autonomous local-image investigation, separate evidence contracts.
No network, reporting, object classification or private coordinate egress.
"""
from pathlib import Path
from datetime import datetime
import json,math,re
from collections import Counter
import numpy as np
from .candidate_review import digest
from . import sungrazer

CAMERAS=("c2","c3","ccor1","ccor2")
TASK_COST={"integrity":1,"trajectory":1,"native_frames":3,"epoch_support":1}
HEX=re.compile(r"[a-f0-9]{64}")
def setup(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS local_review_sources(
      key TEXT PRIMARY KEY,root TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS local_review_tasks(
      key TEXT NOT NULL,version TEXT NOT NULL,task TEXT NOT NULL,cycle INTEGER NOT NULL,
      cost INTEGER NOT NULL,state TEXT NOT NULL,receipt TEXT NOT NULL,
      PRIMARY KEY(key,version,task));
    CREATE TABLE IF NOT EXISTS local_review_attempts(
      cycle INTEGER NOT NULL,key TEXT NOT NULL,version TEXT NOT NULL,task TEXT NOT NULL,
      cost INTEGER NOT NULL,state TEXT NOT NULL,receipt TEXT NOT NULL,
      PRIMARY KEY(cycle,key,version,task));
    CREATE TABLE IF NOT EXISTS local_review_cycles(
      cycle INTEGER PRIMARY KEY,budget INTEGER NOT NULL,target_limit INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS local_review_planned(cycle INTEGER PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS local_review_schedule(
      cycle INTEGER NOT NULL,key TEXT NOT NULL,version TEXT NOT NULL,task TEXT NOT NULL,
      cost INTEGER NOT NULL,PRIMARY KEY(cycle,key,version,task));
    """)
    with db:
        db.execute("""INSERT OR IGNORE INTO local_review_attempts(cycle,key,version,task,cost,state,receipt)
                    SELECT cycle,key,version,task,cost,state,receipt FROM local_review_tasks""")
def source(db,key,root):
    with db:db.execute("INSERT OR REPLACE INTO local_review_sources VALUES(?,?)",(key,str(Path(root).resolve())))
def finite(*values):
    return all(type(v) in (int,float) and math.isfinite(v) for v in values)
def timestamp(o):
    s=datetime.fromisoformat(o["utc"])
    if s.tzinfo is None:raise ValueError("missing UTC offset")
    return s.timestamp()
def observations(p):
    seen=set();times=set();measured=[];predicted=0;bad=0
    for o in p.get("observations",[]):
        try:
            h=o["sha256"];t=timestamp(o)
            if not HEX.fullmatch(h) or h in seen or t in times:raise ValueError("duplicate or invalid exposure")
            seen.add(h);times.add(t)
            if o.get("position_kind")=="predicted_not_centroid":
                predicted+=1;continue
            if not finite(*(o.get(k) for k in ("x_fits_1based","y_fits_1based","solar_x_arcsec","solar_y_arcsec","peak_mad_score"))):raise ValueError("missing measured values")
            measured.append(o)
        except (ValueError,TypeError,KeyError):bad+=1
    return sorted(measured,key=timestamp),predicted,bad
def integrity(survey,p):
    if survey=="xmo":
        unique=set();bad=0
        for d in p.get("detections",[]):
            try:
                a,b=d["science_sha256"],d["reference_sha256"]
                if not HEX.fullmatch(a) or not HEX.fullmatch(b) or a==b or a in unique:raise ValueError("invalid pair")
                if not finite(*(d.get(k) for k in ("ra","dec","mjd","score"))) or not 0<=d["ra"]<360 or not -90<=d["dec"]<=90:raise ValueError("invalid measurement")
                unique.add(a)
            except (ValueError,TypeError,KeyError):bad+=1
        return {"state":"valid" if unique and not bad else "unresolved","independent_exposures":len(unique),"invalid_records":bad}
    a,b,c=observations(p)
    return {"state":"valid" if (a or b) and not c else "unresolved","measured_exposures":len(a),"predicted_exposures":b,"invalid_records":c}
def trajectory(p):
    a,pred,bad=observations(p)
    if bad or len(a)<5:return {"state":"insufficient_measured_support","measured_exposures":len(a),"predicted_exposures":pred}
    t=np.array([timestamp(o) for o in a]);dt=(t-t.mean())/3600
    xy=np.array([[o["solar_x_arcsec"],o["solar_y_arcsec"]] for o in a])
    b=np.linalg.lstsq(np.c_[np.ones(len(t)),dt],xy,rcond=None)[0]
    err=xy-np.c_[np.ones(len(t)),dt]@b
    rms=float(np.sqrt(np.mean(np.sum(err*err,axis=1))))
    speed=float(np.linalg.norm(b[1]))
    return {"state":"computed","measured_exposures":len(a),"span_hours":float(np.ptp(dt)),"max_gap_seconds":float(np.diff(t).max()),
            "linear_rms_arcsec":rms,"speed_arcsec_hour":speed,"velocity_arcsec_hour":b[1].tolist(),
            "background_drift_like":bool(p.get("state")=="background_drift_like" or 100<=b[1,0]<=200 and abs(b[1,1])<=60),
            "shared_motion_unresolved":bool(p.get("state")=="shared_motion_unresolved"),
            "scope":"fit to candidate measurements, not independent discovery evidence"}
def epoch_support(p):
    valid=[d for d in p.get("detections",[]) if d.get("epoch_verified") is True and d.get("registration_verified") is True and d.get("filter_verified") is True and not d.get("image_quality_review") and "zogy" in d.get("methods",[]) and finite(d.get("mjd")) and finite(d.get("score")) and d["score"]>=5]
    nights={math.floor(d["mjd"]-.5) for d in valid}
    return {"state":"multi_night_evidence" if len(nights)>=2 else "insufficient_verified_nights",
            "verified_nights":len(nights),"verified_exposures":len({d["science_sha256"] for d in valid}),
            "scope":"local discovery receipts only; no forced photometry or known-source clearance"}
def native_frames(p,camera,root,cache):
    a,pred,bad=observations(p)
    if bad or not a:return {"state":"insufficient_measured_support","measured_exposures":len(a),"predicted_exposures":pred}
    if root is None:return {"state":"unavailable","reason":"no_source_archive"}
    root=Path(root).resolve();folder=root/camera
    if not folder.is_dir() or folder.is_symlink():return {"state":"unavailable","reason":"missing_camera_folder"}
    out=[]
    for o in a[:12]:
        try:
            name=o["frame"]
            if Path(name).name!=name or "/" in name or "\\" in name:raise ValueError("unsafe frame name")
            path=folder/name
            if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():raise ValueError("missing native frame")
            key=(str(path),o["sha256"])
            f=cache.get(key)
            if f is None:
                f=sungrazer.load(path,camera)
                if f.digest!=o["sha256"]:raise ValueError("digest mismatch")
                if len(cache)>=12:cache.pop(next(iter(cache)))
                cache[key]=f
            if abs(f.t-timestamp(o))>.002:raise ValueError("epoch mismatch")
            x,y=o["x_fits_1based"]-1,o["y_fits_1based"]-1
            a0,b0=f.world(x,y)
            if not finite(float(a0),float(b0)) or math.hypot(a0-o["solar_x_arcsec"],b0-o["solar_y_arcsec"])>2:raise ValueError("coordinate mismatch")
            ix,iy=round(x),round(y)
            if not (8<=ix<f.data.shape[1]-8 and 8<=iy<f.data.shape[0]-8):raise ValueError("outside valid aperture")
            z=f.data[iy-8:iy+9,ix-8:ix+9];yy,xx=np.mgrid[-8:9,-8:9];rr=np.hypot(xx+ix-x,yy+iy-y)
            ap=z[rr<=2];bg=z[(rr>=4)&(rr<=7)];bg=bg[np.isfinite(bg)]
            mask=sungrazer.lasco_c3_bleed_mask(f)
            if mask is not None and mask[iy-8:iy+9,ix-8:ix+9][rr<=2].any():raise ValueError("masked aperture")
            if len(ap)<5 or not np.isfinite(ap).all() or len(bg)<30:raise ValueError("invalid aperture")
            base=float(np.median(bg));mad=float(np.median(np.abs(bg-base))*1.4826)
            if mad<=0:raise ValueError("unresolved noise")
            contrast=float((ap.mean()-base)/mad)
            out.append({"sha256":f.digest,"state":"measured","contrast_mad":contrast})
        except (OSError,ValueError,TypeError,KeyError,IndexError) as e:out.append({"sha256":o.get("sha256"),"state":"unavailable","error":type(e).__name__})
    n=sum(x["state"]=="measured" for x in out)
    return {"state":("native_remeasurement" if n==len(out) else "partial_native_remeasurement") if n else "unavailable","remeasured":n,"attempted":len(out),
            "positive_contrast":sum(x.get("contrast_mad",0)>0 for x in out),"receipts":out,
            "scope":"same exposure local aperture, not independent detection or catalogue clearance"}
def tasks(survey):
    return ("integrity","epoch_support") if survey=="xmo" else ("integrity","trajectory","native_frames")
def run(db,cycle,budget=12,target_limit=4):
    if type(budget) is not int or not 0<=budget<=128 or type(target_limit) is not int or not 1<=target_limit<=32:raise ValueError("local budget")
    setup(db);cache={}
    with db:
        db.execute("INSERT OR IGNORE INTO local_review_cycles VALUES(?,?,?)",(cycle,budget,target_limit))
        if tuple(db.execute("SELECT budget,target_limit FROM local_review_cycles WHERE cycle=?",(cycle,)).fetchone())!=(budget,target_limit):raise ValueError("local config changed")
    # Freeze enrollment per cycle before work. Oldest unserved targets first;
    # remaining work for current evidence version survives process restart.
    scheduled=db.execute("SELECT key,version,task,cost FROM local_review_schedule WHERE cycle=? ORDER BY rowid",(cycle,)).fetchall()
    if not db.execute("SELECT 1 FROM local_review_planned WHERE cycle=?",(cycle,)).fetchone():
        rows=db.execute("""SELECT c.key,c.survey,c.payload,c.first_seen,
            COALESCE((SELECT max(t.cycle) FROM local_review_tasks t WHERE t.key=c.key),-1) last_service
            FROM integration_candidates c WHERE c.survey IN ('xmo','c2','c3','ccor1','ccor2')
            ORDER BY last_service,c.first_seen,c.key""").fetchall()
        def priority(row):
            key,survey,raw,first,last=row;p=json.loads(raw)
            if survey=="xmo":q=min(5,p.get("verified_nights",0))
            else:
                a,_,bad=observations(p)
                q=min(12,len(a))-4*bool(bad)-3*(p.get("state") in ("background_drift_like","shared_motion_unresolved"))
            return (last,first,-q,key)
        rows.sort(key=priority)
        plan=[];left=budget;targets=0
        for key,survey,raw,_,_ in rows:
            p=json.loads(raw);v=digest(p)
            done={r[0]:r[1] for r in db.execute("SELECT task,state FROM local_review_tasks WHERE key=? AND version=?",(key,v))}
            attempts={r[0]:r[1] for r in db.execute("SELECT task,count(*) FROM local_review_attempts WHERE key=? AND version=? GROUP BY task",(key,v))}
            needed=[t for t in tasks(survey) if t not in done or (done[t] in ("unavailable","partial_native_remeasurement") and attempts.get(t,0)<3)]
            if not needed:continue
            selected=[]
            for t in needed:
                c=TASK_COST[t]
                if c>left:break
                selected.append((cycle,key,v,t,c));left-=c
            if selected:plan+=selected;targets+=1
            if targets>=target_limit or left<1:break
        with db:
            db.executemany("INSERT OR IGNORE INTO local_review_schedule VALUES(?,?,?,?,?)",plan)
            db.execute("INSERT INTO local_review_planned VALUES(?)",(cycle,))
        scheduled=db.execute("SELECT key,version,task,cost FROM local_review_schedule WHERE cycle=? ORDER BY rowid",(cycle,)).fetchall()
    for key,v,t,cost in scheduled:
        if db.execute("SELECT 1 FROM local_review_attempts WHERE cycle=? AND key=? AND version=? AND task=?",(cycle,key,v,t)).fetchone():continue
        row=db.execute("SELECT survey,payload FROM integration_candidates WHERE key=?",(key,)).fetchone()
        if row is None or digest(json.loads(row[1]))!=v:
            r={"state":"stale_before_execution","report_allowed":False,"coordinate_egress":False}
            with db:db.execute("INSERT OR IGNORE INTO local_review_attempts VALUES(?,?,?,?,?,?,?)",(cycle,key,v,t,cost,r["state"],json.dumps(r)))
            continue
        survey,raw=row;p=json.loads(raw)
        try:
            if t=="integrity":r=integrity(survey,p)
            else:
                gate=db.execute("SELECT state FROM local_review_tasks WHERE key=? AND version=? AND task='integrity'",(key,v)).fetchone()
                if not gate or gate[0]!="valid":r={"state":"blocked","reason":"invalid evidence integrity"}
                elif t=="trajectory":r=trajectory(p)
                elif t=="epoch_support":r=epoch_support(p)
                else:
                    src=db.execute("SELECT root FROM local_review_sources WHERE key=?",(key,)).fetchone()
                    r=native_frames(p,survey,src[0] if src else None,cache)
        except Exception as exc:r={"state":"unavailable","error":type(exc).__name__}
        r.update(report_allowed=False,coordinate_egress=False)
        with db:
            raw=json.dumps(r,allow_nan=False)
            db.execute("INSERT OR IGNORE INTO local_review_attempts VALUES(?,?,?,?,?,?,?)",(cycle,key,v,t,cost,r["state"],raw))
            db.execute("INSERT OR REPLACE INTO local_review_tasks VALUES(?,?,?,?,?,?,?)",(key,v,t,cycle,cost,r["state"],raw))
    results=db.execute("SELECT task,state,cost FROM local_review_attempts WHERE cycle=?",(cycle,)).fetchall()
    # Never count stale tasks as current evidence. No discovered/cleared labels.
    return {"state":"reviewed","budget":budget,"remaining":budget-sum(r[3] for r in scheduled),"spent":sum(r[2] for r in results),
        "scheduled_targets":len({r[0] for r in scheduled}),"tasks":dict(Counter(r[0] for r in results)),"outcomes":dict(Counter(r[1] for r in results)),
        "report_allowed":False,"coordinate_egress":False}
def review(db,key,p):
    v=digest(p)
    rows=db.execute("SELECT task,state,receipt FROM local_review_tasks WHERE key=? AND version=? ORDER BY task",(key,v)).fetchall()
    return {"version":v,"tasks":[{"task":r[0],"state":r[1],"receipt":json.loads(r[2])} for r in rows],
            "report_allowed":False,"known_object_check":"not_run"}
