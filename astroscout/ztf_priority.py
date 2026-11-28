"""Native AstroScout bright-transient priority. Not a physical classification.

Features are computed at an explicit observation cutoff, using only
individual alert rows and earlier upper limits. A separate V3 gate still
controls admissibility; the model must never override SSO or known reports.
"""
from __future__ import annotations
from pathlib import Path
import json,math
import numpy as np
from .transient_review import review_ztf
from .transient_search import present

REF=("distpsnr1","sgscore1","sgmag1","srmag1","simag1","szmag1","distnr","magnr")
BASE=("first_mag","first_error","first_drb","first_rb","first_band","first_depth","first_depth_margin","first_ref_delta")
BAND=("n","span","first","latest","brightest","mean_error","slope","recent_limit_gap","recent_limit","limit_count","prior_count")
FEATURES=BASE+REF+tuple(f"{b}_{f}" for b in "gri" for f in BAND)+("g_minus_r","r_minus_i","best_mag","n_nights","age_days")
def number(v):
    try:
        x=float(v);return x if np.isfinite(x) else np.nan
    except (TypeError,ValueError):return np.nan
def field(r,k):return r.get("i:"+k,r.get(k))
def jd(r):
    x=number(field(r,"jd"))
    if not np.isfinite(x):
        x=number(r.get("mjd"))+2400000.5
    return x
def known_sso(r):
    v=field(r,"ssnamenr")
    return (present(v) and str(v).strip().lower() not in ("-999","-999.0","-99","-99.0")) or present(r.get("known_sso"))
def quality(r):
    m,e,q=(number(field(r,k)) for k in ("magpsf","sigmapsf","drb"))
    return (r.get("d:tag","valid")=="valid" and str(field(r,"isdiffpos")).lower() in ("1","t","true")
            and 5<m<35 and 0<e<=.25 and (not np.isfinite(q) or q>=.5)
            and not known_sso(r))
def extract(rows,cutoff_jd,horizon=3,trigger_jd=None):
    if horizon not in (0,3):raise ValueError("horizon must be 0 or 3")
    cutoff_jd=float(cutoff_jd)
    if not np.isfinite(cutoff_jd):raise ValueError("invalid cutoff")
    uniq={}
    for r in rows:
        t=jd(r);b=number(field(r,"fid"))
        if not np.isfinite(t) or t>cutoff_jd+1e-8 or b not in (1,2,3):continue
        k=(round(t,7),int(b))
        if k not in uniq or quality(r):uniq[k]=r
    arr=sorted(uniq.values(),key=jd)
    gr=[r for r in arr if quality(r) and number(field(r,"fid")) in (1,2)]
    if not gr:return None
    first=gr[0] if trigger_jd is None else next((r for r in gr if abs(jd(r)-trigger_jd)<1e-6),None)
    if first is None:return None
    t0=jd(first);end=min(cutoff_jd,t0+horizon)
    if horizon==3 and cutoff_jd+1e-7<t0+3:return None
    early=[r for r in arr if t0-1e-8<=jd(r)<=end+1e-8 and quality(r)]
    pre=[r for r in arr if t0-90<=jd(r)<t0-1e-8]
    f=lambda k:number(field(first,k))
    refs=[]
    for k in REF:
        v=f(k)
        refs.append(v if (0<=v<=60 if k.startswith("dist") else 0<=v<=1 if k=="sgscore1" else 0<v<40) else np.nan)
    a=[f("magpsf"),f("sigmapsf"),f("drb"),f("rb"),f("fid"),f("diffmaglim"),f("diffmaglim")-f("magpsf"),refs[-1]-f("magpsf") if refs[-2]<=3 else np.nan]+refs
    last=[]
    for b in (1,2,3):
        rs=[r for r in early if number(field(r,"fid"))==b];ts=np.array([jd(r)-t0 for r in rs]);ms=np.array([number(field(r,"magpsf")) for r in rs]);es=np.array([number(field(r,"sigmapsf")) for r in rs])
        lim=[r for r in pre if number(field(r,"fid"))==b and (r.get("d:tag")=="upperlim" or r.get("upper_limit") is True) and 5<number(field(r,"diffmaglim"))<35]
        prior=[r for r in pre if number(field(r,"fid"))==b and quality(r)]
        latest=lim[-1] if lim else None
        if len(rs):
            slope=float(np.polyfit(ts,ms,1)[0]) if np.ptp(ts)>.2 else np.nan
            a += [np.log1p(len(rs)),np.log1p(np.ptp(ts)),ms[0],ms[-1],ms.min(),np.mean(es),slope]
            last.append((ts[-1],ms[-1]))
        else:
            a += [0,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan];last.append((np.nan,np.nan))
        a += [np.log1p(t0-jd(latest)) if latest else np.nan,number(field(latest,"diffmaglim")) if latest else np.nan,np.log1p(len(lim)),np.log1p(len(prior))]
    def color(i,j):return last[i][1]-last[j][1] if abs(last[i][0]-last[j][0])<=.5 else np.nan
    a += [color(0,1),color(1,2),min(number(field(r,"magpsf")) for r in early),len({int(jd(r)-.5) for r in early}),end-t0]
    x=np.array(a,float)
    if x.shape!=(len(FEATURES),):raise ValueError("feature schema")
    return x

class BrightPriority:
    """JSON only; no pickle, sklearn or third-party inference dependency."""
    def __init__(self,config):
        if config["schema"]!="astroscout-bright-priority-v1" or config["features"]!=list(FEATURES):raise ValueError("schema mismatch")
        self.c=config
    @classmethod
    def load(cls,path):return cls(json.loads(Path(path).read_text(encoding="utf8")))
    def predict(self,x):
        x=np.atleast_2d(np.asarray(x,float));c=self.c
        if x.shape[1]!=len(FEATURES):raise ValueError("feature shape")
        miss=~np.isfinite(x);z=np.where(miss,np.array(c["median"]),x)
        z=np.column_stack([np.clip((z-np.array(c["median"]))/np.array(c["scale"]),-10,10),miss.astype(float)])
        if c["kind"]=="logistic":raw=z@np.array(c["coef"])+c["intercept"]
        elif c["kind"]=="gbt":
            raw=np.full(len(z),c["intercept"],float)
            for t in c["trees"]:
                n=np.zeros(len(z),int);left=np.array(t["left"]);right=np.array(t["right"]);f=np.array(t["feature"]);th=np.array(t["threshold"]);v=np.array(t["value"])
                for _ in range(len(left)):
                    active=left[n]>=0
                    if not active.any():break
                    ii=np.flatnonzero(active);nn=n[ii];n[ii]=np.where(z[ii,f[nn]]<=th[nn],left[nn],right[nn])
                raw+=c["learning_rate"]*v[n]
        else:raise ValueError("unknown model")
        return 1/(1+np.exp(-np.clip(raw,-50,50)))

def review_with_priority(detections,history=None,context=None,model=None,cutoff_jd=None,alert_history=None):
    """Shadow integration. Never overwrites V3 priority or changes dispositions."""
    c=context or {};clean=[]
    for row in detections:
        if cutoff_jd is not None and (not np.isfinite(jd(row)) or jd(row)>float(cutoff_jd)+1e-8):continue
        z=dict(row);z["known_sso"]=known_sso(row)
        if not z["known_sso"]:z["ssnamenr"]=None
        clean.append(z)
    v=review_ztf(clean,history,c)
    result={**v,"bright_peak_score":None,"bright_model_state":"unavailable"}
    if v["disposition"] in ("known_report","insufficient_quality") or c.get("stellar_confirmed") or c.get("vsx_match"):
        result["bright_model_state"]="gated";return result
    if model is None or cutoff_jd is None:return result
    if c.get("alert_history_complete") is False:
        result["bright_model_state"]="incomplete_trigger_history";return result
    rows=alert_history if alert_history is not None else detections
    x=extract(rows,cutoff_jd,model.c["horizon"])
    if x is None:result["bright_model_state"]="insufficient_history";return result
    result["bright_peak_score"]=float(model.predict(x)[0])
    result["bright_model_state"]="scored_brightness_only"
    return result
