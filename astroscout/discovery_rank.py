"""Causal alert trajectory features and object-level risk calibration.

The score separates catalog-labeled SN/TDE sources from AGN controls; it
does not identify every type of transient or prove an astrophysical event.
"""
from __future__ import annotations
import math
import numpy as np
from .ztf_priority import field,jd,number,known_sso

WINDOWS=(0.,1.,3.,7.,14.)
BASE=("log_age","log_n_positive","log_n_negative","n_nights","best_mag","last_mag","median_drb","max_drb","median_err","first_depth_margin","pre_positive","pre_negative","pre_span","ref_sep","ref_star","ref_delta","host_color_gr","host_color_ri")
BAND=("n","neg_n","span","first_mag","last_mag","brightest","faintest","weighted_slope","slope_snr","mag_range","latest_limit","limit_gap","pre_n","pre_neg","pre_median","delta_pre","pre_mad","latest_error")
FEATURES=BASE+tuple(f"{b}_{x}" for b in "gri" for x in BAND)+("g_r","r_i")
def n(r,k):return number(field(r,k))
def sign(r):
    v=str(field(r,"isdiffpos")).lower()
    return 1 if v in ("t","true","1") else -1 if v in ("f","false","0") else 0
def good(r):
    return (r.get("d:tag","valid")=="valid" and sign(r)!=0 and 5<n(r,"magpsf")<35 and 0<n(r,"sigmapsf")<=.25
            and np.isfinite(n(r,"drb")) and n(r,"drb")>=.5 and not known_sso(r))
def clean(rows,cutoff):
    u={}
    for r in rows:
        t=jd(r);b=n(r,"fid")
        if not np.isfinite(t) or t>cutoff+1e-8 or b not in (1,2,3):continue
        k=(round(t,7),int(b))
        if k not in u or (good(r) and not good(u[k])):u[k]=r
    return sorted(u.values(),key=jd)
def mean(v):return float(np.mean(v)) if len(v) else np.nan
def med(v):return float(np.median(v)) if len(v) else np.nan
def latest(rows,k):return n(rows[-1],k) if rows else np.nan
def ref(r,k,lo,hi):
    v=n(r,k);return v if lo<=v<=hi else np.nan
def trajectory_features(rows,trigger,cutoff):
    if not np.isfinite(trigger) or not np.isfinite(cutoff) or cutoff<trigger-1e-8:raise ValueError("invalid observation time")
    rows=clean(rows,cutoff);early=[r for r in rows if jd(r)>=trigger-1e-8 and good(r)]
    pos=[r for r in early if sign(r)==1];neg=[r for r in early if sign(r)==-1]
    pre=[r for r in rows if trigger-90<=jd(r)<trigger-1e-8];pre_good=[r for r in pre if good(r)]
    if not pos:return None
    first=pos[0];m=[n(r,"magpsf") for r in pos]
    dist=ref(first,"distpsnr1",0,60);sg=ref(first,"sgscore1",0,1);rn=ref(first,"magnr",5,35);rd=ref(first,"distnr",0,60)
    g,r,i=(ref(first,k,5,35) for k in ("sgmag1","srmag1","simag1"))
    features=[np.log1p(cutoff-trigger),np.log1p(len(pos)),np.log1p(len(neg)),len({int(jd(r)-.5) for r in early}),min(m),m[-1],med([n(r,"drb") for r in early]),max(n(r,"drb") for r in early),med([n(r,"sigmapsf") for r in early]),n(first,"diffmaglim")-m[0],np.log1p(sum(sign(r)==1 for r in pre_good)),np.log1p(sum(sign(r)==-1 for r in pre_good)),np.log1p(trigger-jd(pre_good[0])) if pre_good else 0,dist,sg,rn-m[0] if rd<=3 else np.nan,g-r,r-i]
    lasts=[]
    for band in (1,2,3):
        rs=[r for r in pos if n(r,"fid")==band];ns=[r for r in neg if n(r,"fid")==band];ps=[r for r in pre_good if n(r,"fid")==band and sign(r)==1];pn=[r for r in pre_good if n(r,"fid")==band and sign(r)==-1]
        lm=[r for r in pre if n(r,"fid")==band and r.get("d:tag")=="upperlim" and 5<n(r,"diffmaglim")<35]
        t=np.array([jd(r)-trigger for r in rs]);m=np.array([n(r,"magpsf") for r in rs]);e=np.array([n(r,"sigmapsf") for r in rs]);pm=np.array([n(r,"magpsf") for r in ps])
        slope=snr=np.nan
        if len(t)>=2 and np.ptp(t)>=.2:
            w=1/(e*e+.03**2);tm=np.average(t,weights=w);mm=np.average(m,weights=w)
            den=np.sum(w*(t-tm)**2)
            if den>0:slope=np.sum(w*(t-tm)*(m-mm))/den;snr=slope*np.sqrt(den)
        features.extend([np.log1p(len(rs)),np.log1p(len(ns)),np.log1p(np.ptp(t)) if len(t) else np.nan,m[0] if len(m) else np.nan,m[-1] if len(m) else np.nan,min(m) if len(m) else np.nan,max(m) if len(m) else np.nan,slope,snr,np.ptp(m) if len(m) else np.nan,latest(lm,"diffmaglim"),np.log1p(trigger-jd(lm[-1])) if lm else np.nan,np.log1p(len(ps)),np.log1p(len(pn)),med(pm),med(pm)-min(m) if len(pm) and len(m) else np.nan,1.4826*med(np.abs(pm-med(pm))) if len(pm) else np.nan,e[-1] if len(e) else np.nan])
        lasts.append((t[-1],m[-1]) if len(m) else (np.nan,np.nan))
    for a,b in [(0,1),(1,2)]:features.append(lasts[a][1]-lasts[b][1] if abs(lasts[a][0]-lasts[b][0])<=.5 else np.nan)
    x=np.asarray(features,float)
    if x.shape!=(len(FEATURES),):raise ValueError("feature schema mismatch")
    return x

def empirical_tail(reference,score):
    """Finite-sample conservative rank p-value with ties counted as >=."""
    a=np.sort(np.asarray(reference,float));s=np.asarray(score,float)
    if not len(a) or not np.isfinite(a).all() or not np.isfinite(s).all():raise ValueError("invalid score")
    return (1+len(a)-np.searchsorted(a,s,side="left"))/(len(a)+1)

class TrajectoryRisk:
    """Calibrate the maximum over all scheduled looks, once per control object.

    The bound applies to exchangeable controls from the calibration population,
    not arbitrary new survey populations. Missing future looks cannot lower
    prior evidence, and no future observations are needed for current scores.
    """
    def __init__(self,train_reference,calibration_max):
        self.train_reference=[np.asarray(a,float) for a in train_reference]
        self.calibration_max=np.asarray(calibration_max,float)
        if len(self.train_reference)!=len(WINDOWS) or not len(self.calibration_max):raise ValueError("calibration schema")
    def standardized(self,raw):
        r=np.asarray(raw,float)
        if r.ndim!=2 or not 0<r.shape[1]<=len(WINDOWS):raise ValueError("trajectory shape")
        return np.column_stack([-np.log(empirical_tail(self.train_reference[j],r[:,j])) for j in range(r.shape[1])])
    def evaluate(self,raw):
        s=self.standardized(raw);m=np.maximum.accumulate(s,axis=1)
        return m,empirical_tail(self.calibration_max,m)
    def to_dict(self):return {"train_reference":[a.tolist() for a in self.train_reference],"calibration_max":self.calibration_max.tolist(),"windows":list(WINDOWS)}
    @classmethod
    def fit(cls,train_control_scores,cal_control_scores):
        train=np.asarray(train_control_scores,float);cal=np.asarray(cal_control_scores,float)
        obj=cls(list(train.T),[0.])
        obj.calibration_max=np.max(obj.standardized(cal),axis=1)
        return obj

def logit(p):
    p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return np.log(p)-np.log1p(-p)

class ConditionalTrajectoryRisk:
    """Brightness-stratified calibration with continuous reference normalization.

    The threshold is controlled by an independent calibration sample of entire
    control trajectories. It is valid under within-stratum exchangeability
    for the declared five looks, not under arbitrary survey drift.
    """
    def __init__(self,boundary,centers,scales,calibration_max):
        self.boundary=float(boundary);self.centers=np.asarray(centers,float);self.scales=np.asarray(scales,float)
        self.calibration_max=[np.asarray(a,float) for a in calibration_max]
        if self.centers.shape!=(2,len(WINDOWS)) or self.scales.shape!=self.centers.shape or not np.isfinite(self.centers).all() or not (self.scales>0).all() or len(self.calibration_max)!=2 or any(len(a)<10 for a in self.calibration_max):raise ValueError("invalid conditional calibration")
    def groups(self,mag):
        v=np.asarray(mag,float)
        if not np.isfinite(v).all():raise ValueError("missing initial magnitude")
        return (v>self.boundary).astype(int)
    def standardized(self,raw,mag):
        z=np.asarray(raw,float);g=self.groups(mag)
        if z.ndim!=2 or z.shape[0]!=len(g) or not 0<z.shape[1]<=len(WINDOWS) or not np.isfinite(z).all():raise ValueError("invalid prefix")
        return (z-self.centers[g,:z.shape[1]])/self.scales[g,:z.shape[1]]
    def evaluate(self,raw,mag):
        g=self.groups(mag);s=np.maximum.accumulate(self.standardized(raw,mag),axis=1);p=np.ones_like(s)
        for k in (0,1):
            p[g==k]=empirical_tail(self.calibration_max[k],s[g==k])
        # Ranking uses continuous evidence as a tie-break, risk thresholds use p alone.
        rank=-p+1e-9/(1+np.exp(-np.clip(s,-50,50)))
        return s,p,rank
    @classmethod
    def fit(cls,reference,reference_mag,calibration,calibration_mag):
        r=np.asarray(reference,float);rm=np.asarray(reference_mag,float);c=np.asarray(calibration,float);cm=np.asarray(calibration_mag,float)
        b=float(np.median(rm));g=(rm>b).astype(int);centers=[];scales=[]
        for k in (0,1):
            a=r[g==k]
            if len(a)<10:raise ValueError("insufficient reference controls")
            loc=np.median(a,axis=0);scale=np.maximum(.25,1.4826*np.median(np.abs(a-loc),axis=0));centers.append(loc);scales.append(scale)
        obj=cls(b,centers,scales,[np.zeros(10),np.zeros(10)])
        mx=np.max(obj.standardized(c,cm),axis=1)
        return cls(b,centers,scales,[mx[cm<=b],mx[cm>b]])
    def to_dict(self):return {"boundary":self.boundary,"centers":self.centers.tolist(),"scales":self.scales.tolist(),"calibration_max":[x.tolist() for x in self.calibration_max]}
    @classmethod
    def from_dict(cls,d):return cls(d["boundary"],d["centers"],d["scales"],d["calibration_max"])

def native_boost(config,x):
    x=np.atleast_2d(np.asarray(x,float));m=np.asarray(config["median"]);s=np.asarray(config["scale"])
    if x.shape[1]!=len(m):raise ValueError("feature shape")
    bad=~np.isfinite(x);z=np.column_stack([np.clip((np.where(bad,m,x)-m)/s,-10,10),bad.astype(float)])
    raw=np.full(len(z),config["intercept"],float)
    for t in config["trees"]:
        n=np.zeros(len(z),int);l=np.asarray(t["left"]);r=np.asarray(t["right"]);f=np.asarray(t["feature"]);th=np.asarray(t["threshold"]);v=np.asarray(t["value"])
        for _ in range(len(l)):
            active=l[n]>=0
            if not active.any():break
            ii=np.flatnonzero(active);nn=n[ii];n[ii]=np.where(z[ii,f[nn]]<=th[nn],l[nn],r[nn])
        raw+=config["learning_rate"]*v[n]
    return raw

class DiscoveryReviewModel:
    """Native NumPy shadow inference. No catalog queries or report submission."""
    def __init__(self,config):
        if config["schema"]!="astroscout-discovery-v5.1" or config["features"]!=list(FEATURES) or config["windows"]!=list(WINDOWS):raise ValueError("checkpoint schema")
        self.config=config;self.risk=ConditionalTrajectoryRisk.from_dict(config["risk"])
    @classmethod
    def load(cls,path):
        import json
        from pathlib import Path
        return cls(json.loads(Path(path).read_text(encoding="utf8")))
    def review(self,rows,trigger,as_of,context=None):
        c=context or {}
        if c.get("official_tns")=="match":return {"state":"known_report"}
        if c.get("history_complete") is not True:return {"state":"incomplete_history"}
        a=clean(rows,as_of)
        if any(known_sso(r) for r in a):return {"state":"moving_object"}
        looks=[h for h in WINDOWS if trigger+h<=as_of+1e-8]
        if not looks:return {"state":"no_eligible_look"}
        x=[trajectory_features(a,trigger,trigger+h) for h in looks]
        if any(v is None for v in x):return {"state":"insufficient_evidence"}
        x=np.array(x);p=native_boost(self.config["pooled"],x)
        h=np.array([native_boost(self.config["horizons"][i],x[i])[0] for i in range(len(x))])
        z=(p+h)/2
        s,risk,rank=self.risk.evaluate(z[None,:],[x[0,FEATURES.index("best_mag")]])
        return {"state":"review_priority","days":looks,"evidence":s[0].tolist(),"control_risk_p":risk[0].tolist(),"ranking_score":float(rank[0,-1]),"review_at_10pct":bool(risk[0,-1]<=.1),"scope":"catalog AGN control risk, not discovery probability; no report submitted"}
