"""Read-only coronagraph candidate search. Pixel tracklets, not comet identifications."""
import argparse,hashlib,json,math,re
from pathlib import Path
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter,maximum_filter,binary_erosion,binary_opening,binary_dilation
from scipy.spatial import cKDTree
from astropy.io import fits
from astropy.wcs import WCS
import requests

INSTRUMENTS=("c2","c3","ccor1","ccor2")
MAX_BYTES=24*1024*1024
MAX_FRAMES=24
# Conservative interior annuli in arcsec, assuming approximate solar radius
# 960 arcsec. Instrument mask/occulting geometry remains a review requirement.
RADII={"c2":(2400,5500),"c3":(4200,26000),"ccor1":(4600,15000),"ccor2":(3800,20000)}
def sha(raw):return hashlib.sha256(raw).hexdigest()
def url_for(camera,date):
    day=datetime.strptime(date,"%Y-%m-%d").strftime("%y%m%d")
    if camera in ("c2","c3"):
        return f"https://umbra.nascom.nasa.gov/pub/lasco/lastimage/level_05/{day}/{camera}/"
    if camera in ("ccor1","ccor2"):return f"https://services.swpc.noaa.gov/products/{camera}/fits/"
    raise ValueError("unknown instrument")
def get(url,cap):
    with requests.get(url,stream=True,timeout=(8,25),allow_redirects=False) as r:
        if r.status_code!=200:raise ValueError(f"HTTP {r.status_code}")
        raw=bytearray()
        for b in r.iter_content(262144):
            raw.extend(b)
            if len(raw)>cap:raise ValueError("response size cap")
        return bytes(raw)
def download(camera,date,root,limit=12):
    if not (4 if camera=="c3" else 5)<=limit<=MAX_FRAMES:raise ValueError("invalid frame limit")
    base=url_for(camera,date);root=Path(root);root.mkdir(parents=True,exist_ok=True)
    try:listing=get(base,2*1024*1024).decode("utf-8")
    except (ValueError,requests.RequestException,UnicodeError):
        if camera not in ("c2","c3"):raise
        listing=""
    pattern=r'(?i)href=["\']([A-Za-z0-9_.-]+\.(?:fts|fits))["\']'
    names=set(re.findall(pattern,listing))
    if camera in ("ccor1","ccor2"):
        day=datetime.strptime(date,"%Y-%m-%d").strftime("%Y%m%d")
        name_pattern=rf"{camera.upper()}_[A-Za-z0-9]+_{day}T[0-9]{{6}}_[A-Za-z0-9_]+\.fits"
        names={name for name in names if re.fullmatch(name_pattern,name)}
    if not names and camera in ("c2","c3"):
        day=datetime.strptime(date,"%Y-%m-%d").strftime("%y%m%d")
        base=f"https://lasco-www.nrl.navy.mil/lz/level_05/{day}/{camera}/"
        header=get(base+"img_hdr.txt",2*1024*1024).decode("utf-8",errors="replace")
        names=set(re.findall(r"(?i)\b[A-Za-z0-9_-]+\.(?:fts|fits)\b",header))
    names=sorted(names)[-limit:]
    if not names:raise ValueError("no FITS names")
    records=[]
    for name in names:
        raw=get(base+name,MAX_BYTES)
        if not raw.startswith(b"SIMPLE  ="):raise ValueError("not FITS")
        p=root/name
        if p.exists() and p.read_bytes()!=raw:raise ValueError("existing file differs")
        if not p.exists():
            with p.open("xb") as f:f.write(raw)
        records.append({"name":name,"source_url":base+name,"sha256":sha(raw),"bytes":len(raw)})
    return records
@dataclass
class Frame:
    name:str
    digest:str
    t:float
    camera:str
    group:tuple
    data:np.ndarray
    header:object
    wcs:object=None
    def world(self,x,y):
        h=self.header
        if self.wcs is not None:
            a,b=self.wcs.pixel_to_world_values(x,y)
            return ((a+180)%360-180)*3600,b*3600
        a=(x+1-h["CRPIX1"])*h["CDELT1"];b=(y+1-h["CRPIX2"])*h["CDELT2"]
        c,s=math.cos(math.radians(h["CROTA2"])),math.sin(math.radians(h["CROTA2"]))
        return c*a-s*b,s*a+c*b
    def pixel(self,a,b):
        h=self.header
        if self.wcs is not None:return self.wcs.world_to_pixel_values(a/3600,b/3600)
        c,s=math.cos(math.radians(h["CROTA2"])),math.sin(math.radians(h["CROTA2"]))
        return (c*a+s*b)/h["CDELT1"]+h["CRPIX1"]-1,(-s*a+c*b)/h["CDELT2"]+h["CRPIX2"]-1
def _utc(value, clock=None):
    stamp=str(value).strip().replace("/","-")
    if "T" not in stamp and clock is not None:
        stamp+="T"+str(clock).strip()
    if "T" not in stamp:
        raise ValueError("date without UTC exposure time")
    parsed=datetime.fromisoformat(stamp.replace("Z","+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _exposure_midpoint(header,camera):
    if camera in ("c2","c3"):
        if str(header.get("TIMESYS","UTC")).strip().upper() not in ("UTC","UT"):
            raise ValueError("unsupported LASCO time system")
        exposure=float(header["EXPTIME"])
        if not math.isfinite(exposure) or not 0<exposure<=86400:
            raise ValueError("invalid exposure")
        start=_utc(header["DATE-OBS"],header.get("TIME-OBS"))
        expected=start+timedelta(seconds=exposure/2)
        if "MID_DATE" not in header and "MID_TIME" not in header:
            return expected
        if "MID_DATE" not in header or "MID_TIME" not in header:
            raise ValueError("incomplete LASCO midpoint")
        day=float(header["MID_DATE"])
        seconds=float(header["MID_TIME"])
        if not day.is_integer() or not 40000<=day<=100000 or not 0<=seconds<86400:
            raise ValueError("invalid LASCO midpoint")
        midpoint=datetime(1858,11,17,tzinfo=timezone.utc)+timedelta(days=day,seconds=seconds)
        if abs((midpoint-expected).total_seconds())>2:
            raise ValueError("LASCO midpoint inconsistent with exposure start")
        return midpoint
    begin=_utc(header["DATE-BEG"]) if header.get("DATE-BEG") else None
    end=_utc(header["DATE-END"]) if header.get("DATE-END") else None
    if header.get("DATE-AVG"):
        midpoint=_utc(header["DATE-AVG"])
    elif begin is not None and end is not None:
        midpoint=begin+(end-begin)/2
    else:
        midpoint=_utc(header["DATE-OBS"],header.get("TIME-OBS"))
    if (begin is not None and midpoint<begin) or (end is not None and midpoint>end):
        raise ValueError("CCOR midpoint outside exposure window")
    return midpoint


def load(path,camera):
    path=Path(path)
    if not 0<path.stat().st_size<=MAX_BYTES:raise ValueError("FITS size cap")
    raw=path.read_bytes()
    from io import BytesIO
    with fits.open(BytesIO(raw),memmap=False) as hdus:
        candidates=[h for h in hdus if h.header.get("NAXIS")==2 and h.header.get("NAXIS1",0)<=4096 and h.header.get("NAXIS2",0)<=4096]
        if len(candidates)!=1:raise ValueError("ambiguous or oversized image HDU")
        obj=candidates[0];h=obj.header.copy();data=np.asarray(obj.data,dtype=np.float32)
    if data.ndim!=2 or min(data.shape)<64 or np.isfinite(data).mean()<.4:raise ValueError("invalid image")
    w=None
    if camera in ("c2","c3"):
        if h.get("INSTRUME")!="LASCO" or str(h.get("DETECTOR")).lower()!=camera or str(h.get("TELESCOP")).strip()!="SOHO":raise ValueError("instrument mismatch")
        if (h.get("CTYPE1"),h.get("CTYPE2"))!=("SOLAR-X","SOLAR-Y") or any(str(h.get(k)).lower()!="arcsec" for k in ("CUNIT1","CUNIT2")) or any(float(h.get(k,1))!=0 for k in ("CRVAL1","CRVAL2")):raise ValueError("unsupported LASCO coordinates")
        exp=float(h["EXPTIME"])
        if not math.isfinite(exp) or exp<=0:raise ValueError("invalid exposure")
        data/=exp
        group=(camera,data.shape,str(h["FILTER"]),str(h["POLAR"]),str(h.get("RECTIFY")))
    else:
        if str(h.get("INSTRUME")).lower()!=camera or str(h.get("LEVEL")) not in ("1A","1B"):raise ValueError("unsupported CCOR instrument/product")
        w=WCS(h,naxis=2)
        if not all(str(u)=="deg" for u in w.wcs.cunit) or list(w.wcs.ctype)!=["HPLN-ZPN","HPLT-ZPN"]:raise ValueError("unsupported CCOR WCS")
        # The compressed float HDU can carry BLANK=0, which astropy
        # ignores for float data. Mask before interpolation.
        data[data==0]=np.nan
        if np.isfinite(data).mean()<.4:
            raise ValueError("insufficient valid CCOR pixels")
        group=(camera,data.shape,str(h["LEVEL"]),str(h.get("BUNIT")))
    if any(not math.isfinite(float(h[k])) for k in ("CRPIX1","CRPIX2","CDELT1","CDELT2")) or min(abs(float(h[k])) for k in ("CDELT1","CDELT2"))<=0:raise ValueError("invalid geometry")
    return Frame(path.name,sha(raw),_exposure_midpoint(h,camera).timestamp(),camera,group,data,h,w)

def lasco_c3_bleed_mask(frame):
    """Conservative C3 warning for a bright, extended native detector-row plateau."""
    if frame.camera!="c3" or frame.header.get("BITPIX")!=16:
        return None
    peak=float(frame.header.get("DATAMAX",0))
    background=float(frame.header.get("DATAAVG",0))
    exposure=float(frame.header["EXPTIME"])
    if not math.isfinite(peak) or not math.isfinite(background) or peak<8000 or peak<4*background:
        return None
    high=frame.data>=.90*peak/exposure
    plateau=binary_opening(high,structure=np.ones((1,9),dtype=bool))
    if not plateau.any():
        return None
    return binary_dilation(plateau,structure=np.ones((9,5),dtype=bool))


def register(frames, *, radii=None, native_field=False):
    ref=frames[0];step=max(1,math.ceil(max(ref.data.shape)/1024))
    yy,xx=np.mgrid[0:ref.data.shape[0]:step,0:ref.data.shape[1]:step].astype(float)
    a,b=ref.world(xx,yy);r=np.hypot(a,b);lo,hi=RADII[ref.camera] if radii is None else radii
    geom=(r>=lo)&np.isfinite(r)
    if not native_field:geom&=r<=hi
    cube=[]
    for f in frames:
        px,py=f.pixel(a,b)
        finite=np.isfinite(px)&np.isfinite(py)
        bleed=lasco_c3_bleed_mask(f)
        data=f.data if bleed is None else np.where(bleed,np.nan,f.data)
        z=map_coordinates(data,[np.where(finite,py,-1),np.where(finite,px,-1)],order=1,mode="constant",cval=np.nan,prefilter=False)
        z[~geom|~finite]=np.nan
        cube.append(z.astype(np.float32))
    return np.asarray(cube),ref,step
def score_maps(cube):
    # Robust background from the same compatible short sequence, followed
    # by compact-source bandpass and local block MAD. Not calibrated sigma.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        bg=np.nanmedian(cube,axis=0)
    result=[]
    count=np.isfinite(cube).sum(axis=0)
    for frame in cube:
        valid=np.isfinite(frame)&np.isfinite(bg)&(count>=3)
        r=np.where(valid,frame-bg,0.)
        sm=gaussian_filter(r,1)-gaussian_filter(r,4)
        good=binary_erosion(valid,iterations=6,border_value=0)
        score=np.full_like(sm,np.nan)
        for y in range(0,sm.shape[0],64):
            for x in range(0,sm.shape[1],64):
                sl=(slice(y,y+64),slice(x,x+64));v=sm[sl][good[sl]]
                if len(v)<64:continue
                med=np.median(v);mad=1.4826*np.median(abs(v-med))
                if mad>0:score[sl]=(sm[sl]-med)/mad
        result.append(np.where(good,score,np.nan))
    return np.asarray(result,dtype=np.float32)


def peaks(cube,threshold=5.,cap=100):
    result=[]
    for score in score_maps(cube):
        clean=np.nan_to_num(score,nan=-np.inf)
        cand=np.isfinite(score)&(score>=threshold)&(clean==maximum_filter(clean,5))
        ys,xs=np.where(cand);idx=np.argsort(-score[ys,xs],kind="stable")[:cap]
        result.append(np.column_stack((xs[idx],ys[idx],score[ys[idx],xs[idx]])))
    return result

def tracks(points,times,min_hits=5,tolerance=2.5,min_speed=.7,max_speed=100.,*,max_missed=0):
    """Link the requested number of observed peaks; optionally bridge one interior miss."""
    if max_missed not in (0,1):raise ValueError("max_missed must be 0 or 1")
    if len(points)!=len(times) or len(times)<min_hits or np.any(np.diff(times)<=0):return []
    trees=[cKDTree(p[:,:2]) if len(p) else None for p in points]
    candidates={}
    for i in range(len(points)-min_hits+1):
        dt=times[i+1]-times[i]
        if not 0<dt<=1.:continue
        for j,a in enumerate(points[i]):
            if trees[i+1] is None:continue
            for k in trees[i+1].query_ball_point(a[:2],max_speed*dt):
                b=points[i+1][k];v=(b[:2]-a[:2])/dt
                if not min_speed<=np.linalg.norm(v)<=max_speed:continue
                hit=[(i,j),(i+1,k)]
                missed=0
                for q in range(i+2,len(points)):
                    if times[q]-times[hit[-1][0]]>1.:break
                    if trees[q] is None:
                        if missed<max_missed:
                            missed+=1;continue
                        break
                    # Refit after each match rather than extrapolating two noisy centroids.
                    ti=np.array([times[f]-times[i] for f,_ in hit]);xy=np.array([points[f][m,:2] for f,m in hit])
                    design=np.column_stack((np.ones(len(ti)),ti));beta=np.linalg.lstsq(design,xy,rcond=None)[0]
                    pred=beta[0]+(times[q]-times[i])*beta[1]
                    dist,m=trees[q].query(pred,distance_upper_bound=tolerance)
                    if not np.isfinite(dist):
                        if missed<max_missed:
                            missed+=1;continue
                        break
                    hit.append((q,int(m)))
                if len(hit)<min_hits:continue
                ti=np.array([times[f]-times[i] for f,_ in hit]);xy=np.array([points[f][m,:2] for f,m in hit])
                d=np.column_stack((np.ones(len(ti)),ti));beta=np.linalg.lstsq(d,xy,rcond=None)[0]
                resid=np.linalg.norm(xy-d@beta,axis=1);speed=np.linalg.norm(beta[1])
                if np.max(resid)>tolerance or not min_speed<=speed<=max_speed or np.linalg.norm(xy[-1]-xy[0])<3:continue
                key=tuple(hit)
                candidates[key]={"hits":hit,"velocity_px_hour":beta[1].tolist(),"rms_px":float(np.sqrt(np.mean(resid**2))),"median_peak":float(np.median([points[f][m,2] for f,m in hit])),
                    "missing_frame_indices":sorted(set(range(hit[0][0],hit[-1][0]+1))-{f for f,_ in hit})}
    # suppress overlapping hypotheses, longest/least residual first
    out=[];used=set()
    for k,v in sorted(candidates.items(),key=lambda x:(-len(x[0]),x[1]["rms_px"],-x[1]["median_peak"],x[0])):
        if used.intersection(k):continue
        used.update(k);out.append(v)
    return out

def stack_observations(hypothesis,frames,ref,step,reference_hours,times):
    """Native-aperture local contrast on predicted positions, not independent detections."""
    dt=(np.asarray(times)-reference_hours)[:,None]
    xy=np.asarray(hypothesis["reference_xy"])+dt*np.asarray(hypothesis["velocity_px_hour"])+.5*dt**2*np.asarray(hypothesis.get("acceleration_px_hour2",[0.,0.]))
    out=[]
    for i,(f,(x,y)) in enumerate(zip(frames,xy)):
        a,b=ref.world(x*step,y*step);px,py=f.pixel(a,b)
        obs={"frame":f.name,"sha256":f.digest,"utc":datetime.fromtimestamp(f.t,timezone.utc).isoformat(),
             "position_kind":"predicted_not_centroid","score":hypothesis["frame_scores"][i],"state":"unavailable"}
        if not all(math.isfinite(float(v)) for v in (a,b,px,py)):
            out.append(obs);continue
        obs.update(x_fits_1based=float(px+1),y_fits_1based=float(py+1),solar_x_arcsec=float(a),solar_y_arcsec=float(b))
        ix,iy=round(float(px)),round(float(py))
        if not (8<=ix<f.data.shape[1]-8 and 8<=iy<f.data.shape[0]-8):
            out.append(obs);continue
        patch=f.data[iy-8:iy+9,ix-8:ix+9]
        yy,xx=np.mgrid[iy-8:iy+9,ix-8:ix+9]
        r=np.hypot(xx-px,yy-py)
        ap=patch[r<=2];bg=patch[(r>=4)&(r<=7)]
        bleed=lasco_c3_bleed_mask(f)
        if bleed is not None and bleed[iy-8:iy+9,ix-8:ix+9][r<=2].any():
            obs["state"]="masked";out.append(obs);continue
        if len(ap)<5 or not np.isfinite(ap).all() or np.isfinite(bg).sum()<30:
            out.append(obs);continue
        bg=bg[np.isfinite(bg)];base=float(np.median(bg));mad=float(1.4826*np.median(abs(bg-base)))
        obs.update(state="local_native_contrast",aperture_pixels=len(ap),aperture_sum_above_background=float(np.sum(ap-base)),
                   native_background=base,native_local_mad=mad,
                   native_mean_contrast_mad=float((np.mean(ap)-base)/mad) if mad>0 else None)
        out.append(obs)
    return out

def format_tracks(found,pts,frames,ref,step):
    candidates=[]
    for track in found:
        obs=[]
        for i,j in track["hits"]:
            x,y,z=pts[i][j];a,b=ref.world(x*step,y*step);px,py=frames[i].pixel(a,b)
            obs.append({"frame":frames[i].name,"sha256":frames[i].digest,"utc":datetime.fromtimestamp(frames[i].t,timezone.utc).isoformat(),"x_fits_1based":float(px+1),"y_fits_1based":float(py+1),"solar_x_arcsec":float(a),"solar_y_arcsec":float(b),"peak_mad_score":float(z)})
        if not all(math.isfinite(o[k]) for o in obs for k in ("x_fits_1based","y_fits_1based","solar_x_arcsec","solar_y_arcsec")):continue
        inward=math.hypot(obs[-1]["solar_x_arcsec"],obs[-1]["solar_y_arcsec"])<math.hypot(obs[0]["solar_x_arcsec"],obs[0]["solar_y_arcsec"])
        tt=np.array([(datetime.fromisoformat(o["utc"]).timestamp()-datetime.fromisoformat(obs[0]["utc"]).timestamp())/3600 for o in obs])
        xy=np.array([[o["solar_x_arcsec"],o["solar_y_arcsec"]] for o in obs])
        velocity=np.linalg.lstsq(np.column_stack((np.ones(len(tt)),tt)),xy,rcond=None)[0][1]
        # The apparent sidereal drift due to solar motion is near 150
        # arcsec/hour. Broad diagnostic band, not a catalogue clearance.
        drift=100<=velocity[0]<=200 and abs(velocity[1])<=60
        candidates.append(dict({k:v for k,v in track.items() if k!="hits"},observations=obs,inward=inward,velocity_solar_arcsec_hour=velocity.tolist(),
            state="background_drift_like" if drift else "unverified_tracklet",known_object_check="not_run",report_allowed=False))
    for item in candidates:
        v=np.array(item["velocity_solar_arcsec_hour"])
        support=sum(np.linalg.norm(v-np.array(other["velocity_solar_arcsec_hour"]))<=40 for other in candidates)
        item["similar_motion_tracklets"]=int(support)
        if support>=3 and item["state"]=="unverified_tracklet":item["state"]="shared_motion_unresolved"
    return candidates

def c2_edge_search(frames, *, peak_cap=3000, pair_cap=150000):
    """Separate weak edge pass. All limits explicit; no truth coordinates."""
    radii=(5350.,6900.)
    cube,ref,step=register(frames,radii=radii)
    scores=score_maps(cube)
    times=np.array([(f.t-ref.t)/3600 for f in frames])
    pts=[];counts=[]
    for score in scores:
        finite=np.isfinite(score)
        clean=np.where(finite,score,-np.inf)
        y,x=np.where(finite&(score>=3.5)&(clean==maximum_filter(clean,3)))
        counts.append(len(x))
        pts.append(np.column_stack((x,y,score[y,x])))
    receipt={"radii_arcsec":list(radii),"threshold":3.5,"peak_counts":counts,
             "peak_cap_per_frame":peak_cap,"pair_cap":pair_cap,
             "max_speed_analysis_px_hour":120./step,"tolerance_analysis_px":3.,
             "valid_score_pixels_per_frame":[int(np.count_nonzero(np.isfinite(v))) for v in scores],
             "report_allowed":False,"scope":"bounded C2 outer field; not full detector or calibrated sensitivity"}
    if max(counts,default=0)>peak_cap:
        return dict(receipt,state="budget_exceeded",reason="peak_cap",tracks=[])
    # Count seeds before entering expensive linking; do not silently discard peaks.
    pairs=0
    for i in range(len(pts)-1):
        dt=times[i+1]-times[i]
        if 0<dt<=1 and len(pts[i]) and len(pts[i+1]):
            pairs+=int(cKDTree(pts[i][:,:2]).count_neighbors(cKDTree(pts[i+1][:,:2]),120./step*dt))
    receipt["seed_pairs"]=pairs
    if pairs>pair_cap:
        return dict(receipt,state="budget_exceeded",reason="seed_pair_cap",tracks=[])
    found=tracks(pts,times,tolerance=3.,max_speed=120./step)
    candidates=format_tracks(found,pts,frames,ref,step)
    for t in candidates:t["search_pass"]="c2_edge_weak"
    # Secondary, more permissive search. Strict tracks are never replaced.
    # Count both runs against the explicit seed budget.
    receipt["gap_pass_state"]="budget_exceeded"
    if 2*pairs<=pair_cap:
        bridged=tracks(pts,times,tolerance=3.,max_speed=120./step,max_missed=1)
        gapped=[v for v in bridged if v["missing_frame_indices"] and
                not any(set(v["hits"])<=set(h["hits"]) for h in found)]
        extra=format_tracks(gapped,pts,frames,ref,step)
        for t in extra:
            t["search_pass"]="c2_edge_gap"
            t["missing_exposures"]=[{"frame":frames[i].name,"sha256":frames[i].digest} for i in t["missing_frame_indices"]]
        candidates.extend(extra)
        receipt["gap_pass_state"]="screened"
        receipt["gap_proposals"]=len(extra)
    return dict(receipt,state="screened",tracks=candidates)

def native_field_search(frames, *, pair_cap=150000, peak_cap=3000, min_hits=5):
    """Contiguous reference-detector footprint outside conservative inner mask.

    No outer radial limit. Finite-pixel support and known masks are enforced
    by register/score_maps; unknown instrument masks remain a limitation.
    Regional thresholds do not impose independent trajectory boundaries.
    """
    cube,ref,step=register(frames,native_field=True)
    maps=score_maps(cube)
    yy,xx=np.mgrid[:cube.shape[1],:cube.shape[2]]
    a,b=ref.world(xx*step,yy*step)
    r=np.hypot(a,b)
    outer=RADII[ref.camera][1]
    # Same score map on both sides; use the permissive outer threshold
    # near the old boundary to avoid masking a crossing trajectory.
    threshold=np.where(r>=outer*.95,3.5,5.)
    pts=[];counts=[]
    for score in maps:
        valid=np.isfinite(score);clean=np.where(valid,score,-np.inf)
        y,x=np.where(valid&(score>=threshold)&(clean==maximum_filter(clean,3)))
        counts.append(len(x));pts.append(np.column_stack((x,y,score[y,x])))
    t=np.array([(f.t-ref.t)/3600 for f in frames])
    receipt={"field":"reference_detector_no_outer_radius","inner_mask_arcsec":RADII[ref.camera][0],
        "reference_frame":ref.name,"analysis_shape":list(cube.shape[1:]),"analysis_step":step,
        "finite_registered_pixels_per_frame":[int(np.isfinite(z).sum()) for z in cube],
        "eligible_score_pixels_per_frame":[int(np.isfinite(z).sum()) for z in maps],
        "peak_counts":counts,"peak_cap":peak_cap,"pair_cap":pair_cap,
        "max_sampled_radius_arcsec":float(np.max(r[np.any(np.isfinite(maps),axis=0)])) if np.any(np.isfinite(maps)) else None,
        "calibrated_instrument_mask":False,"search_complete":False,"report_allowed":False}
    if max(counts,default=0)>peak_cap:
        return dict(receipt,state="budget_exceeded",reason="peak_cap",tracks=[]),cube
    pairs=0
    for i in range(len(pts)-1):
        dt=t[i+1]-t[i]
        if 0<dt<=1 and len(pts[i]) and len(pts[i+1]):
            pairs+=int(cKDTree(pts[i][:,:2]).count_neighbors(cKDTree(pts[i+1][:,:2]),120./step*dt))
    receipt["seed_pairs"]=pairs
    if pairs>pair_cap:
        return dict(receipt,state="budget_exceeded",reason="seed_pair_cap",tracks=[]),cube
    found=tracks(pts,t,tolerance=3.,max_speed=120./step,min_speed=.7/step,min_hits=min_hits)
    candidates=format_tracks(found,pts,frames,ref,step)
    for h in candidates:
        h["search_pass"]="native_field"
        rr=[math.hypot(o["solar_x_arcsec"],o["solar_y_arcsec"]) for o in h["observations"]]
        h["crosses_former_outer_boundary"]=min(rr)<outer<max(rr)
    receipt["proposal_count"]=len(candidates)
    return dict(receipt,state="bounded_screening",tracks=candidates),cube

def search(paths,camera,*,stack_config=None,beam_search=False):
    paths=list(paths)
    if camera not in INSTRUMENTS or len(paths)>MAX_FRAMES:raise ValueError("invalid camera or frame budget")
    groups={};reject=[]
    for p in paths:
        try:
            f=load(p,camera);groups.setdefault(f.group,[]).append(f)
        except Exception as e:reject.append({"name":Path(p).name,"reason":type(e).__name__,"detail":str(e)[:160]})
    out=[]
    for key,frames in groups.items():
        frames.sort(key=lambda f:f.t)
        from collections import Counter
        times=Counter(f.t for f in frames);hashes=Counter(f.digest for f in frames)
        duplicate=[f for f in frames if times[f.t]>1 or hashes[f.digest]>1]
        if duplicate:
            reject.append({"group":str(key),"reason":"duplicate exposure","excluded":[{"name":f.name,"sha256":f.digest,"utc":datetime.fromtimestamp(f.t,timezone.utc).isoformat()} for f in duplicate]})
            # All representations of an ambiguous exposure are excluded, even
            # if one looks better. Preserve the conflict and do not count it twice.
            frames=[f for f in frames if times[f.t]==1 and hashes[f.digest]==1]
        min_hits=4 if camera=="c3" else 5
        if len(frames)<min_hits:
            reject.append({"group":str(key),"reason":"insufficient compatible frames","frames":len(frames)});continue
        cube,ref,step=register(frames);pts=peaks(cube)
        t=np.array([(f.t-ref.t)/3600 for f in frames])
        found=tracks(pts,t,max_speed=100/step,min_speed=.7/step,min_hits=min_hits)
        candidates=format_tracks(found,pts,frames,ref,step)
        for candidate in candidates:candidate["search_pass"]="core"
        group={"group":str(key),"frames":[{"name":f.name,"sha256":f.digest,"utc":datetime.fromtimestamp(f.t,timezone.utc).isoformat()} for f in frames],"analysis_step":step,"compatible_input_only":True,"required_measured_hits":min_hits,"peak_counts":[len(x) for x in pts],"tracks":candidates}
        if camera=="c2":
            edge=c2_edge_search(frames)
            group["edge_search"]={k:v for k,v in edge.items() if k!="tracks"}
            # Retain proposals from both passes: overlap is possible, and
            # proposal counts must not be interpreted as unique objects.
            group["tracks"].extend(edge["tracks"])
        field,wide=native_field_search(frames,min_hits=min_hits)
        group["native_field_search"]={k:v for k,v in field.items() if k!="tracks"}
        group["tracks"].extend(field["tracks"])
        if beam_search:
            from .sungrazer_beam import beam_tracks
            maps=score_maps(wide)
            bpts=[];counts=[]
            for score in maps:
                valid=np.isfinite(score);clean=np.where(valid,score,-np.inf)
                y,x=np.where(valid&(score>=3.5)&(clean==maximum_filter(clean,3)))
                counts.append(len(x));bpts.append(np.column_stack((x,y,score[y,x])))
            if max(counts)>3000:
                result={"state":"budget_exceeded","reason":"peak_cap","tracks":[]}
            else:
                result=beam_tracks(bpts,t,max_speed=120./step,max_acceleration=40./step,ranked_budget=True,min_hits=min_hits)
            extra=format_tracks(result.pop("tracks"),bpts,frames,ref,step)
            for h in extra:h["search_pass"]="multi_hypothesis"
            group["beam_search"]=dict(result,peak_counts=counts,proposal_count=len(extra))
            group["tracks"].extend(extra)
        if camera=="c3":
            group["saturation_warnings"]=[{"frame":f.name,"state":"bright_source_row_bleed",
                                            "masked_native_pixels":int(np.count_nonzero(mask))}
                                           for f in frames if (mask:=lasco_c3_bleed_mask(f)) is not None]
        if stack_config is not None:
            from .sungrazer_stack import StackBudgetError, shift_and_stack
            try:
                stack_cube=wide
                from dataclasses import replace
                config=replace(stack_config,min_frames=min_hits) if camera=="c3" else stack_config
                group["stack"]=shift_and_stack(stack_cube,t,config)
                group["stack"]["field_scope"]="reference_detector_no_outer_radius"
                for h in group["stack"]["hypotheses"]:
                    h["observations"]=stack_observations(h,frames,ref,step,group["stack"]["reference_hours"],t)
                    h["known_object_check"]="not_run"
                    h["report_allowed"]=False
            except StackBudgetError as error:
                group["stack"]={"state":"budget_exceeded","reason":str(error),"report_allowed":False}
            group["stack_reference_frame"]=ref.name
        out.append(group)
    return {"camera":camera,"groups":out,"rejected":reject,"report_allowed":False,"scope":"uncalibrated short-sequence tracklets; compatible retained frames, optional edge gap pass, not proof of uninterrupted original exposures; drift tags are heuristic; stars, planets, CME, spacecraft dust, registration errors and known comets not cleared"}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--camera",choices=INSTRUMENTS,required=True);p.add_argument("--date",required=True);p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--download",action="store_true");p.add_argument("--limit",type=int,default=12)
    p.add_argument("--shift-and-stack",action="store_true",help="Experimental weak linear/quadratic-motion screening")
    p.add_argument("--stack-max-speed",type=float,help="Maximum motion in registered analysis pixels per hour")
    p.add_argument("--stack-velocity-step",type=float,help="Coarse velocity spacing in registered analysis pixels per hour")
    p.add_argument("--stack-grid-drift",type=float,help="Maximum interior velocity-grid displacement in analysis pixels")
    p.add_argument("--beam-search",action="store_true")
    p.add_argument("--stack-max-acceleration",type=float,default=0.)
    p.add_argument("--stack-acceleration-step",type=float,default=12.)
    a=p.parse_args()
    if not a.shift_and_stack and (a.stack_max_speed is not None or a.stack_velocity_step is not None or a.stack_grid_drift is not None or a.stack_max_acceleration!=0 or a.stack_acceleration_step!=12.):
        p.error("stack speed options require --shift-and-stack")
    for value in (a.stack_max_speed,a.stack_velocity_step,a.stack_grid_drift):
        if value is not None and (not math.isfinite(value) or value<=0):
            p.error("stack speed options must be finite and positive")
    if a.output.exists() or not 5<=a.limit<=MAX_FRAMES:raise ValueError("output exists or invalid limit")
    source=download(a.camera,a.date,a.input,a.limit) if a.download else []
    paths=[a.input/r["name"] for r in source] if source else sorted(p for p in a.input.iterdir() if p.suffix.lower() in (".fits",".fts"))[-a.limit:]
    from .sungrazer_stack import StackConfig
    stack_config=None
    if a.shift_and_stack:
        defaults=StackConfig()
        stack_config=StackConfig(max_speed=a.stack_max_speed or defaults.max_speed,
                                 velocity_step=a.stack_velocity_step or defaults.velocity_step,
                                 max_grid_drift_px=a.stack_grid_drift,max_acceleration=a.stack_max_acceleration,acceleration_step=a.stack_acceleration_step)
    result=search(paths,a.camera,stack_config=stack_config,beam_search=a.beam_search);result["downloads"]=source
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(a.camera,"frames",sum(len(g["frames"]) for g in result["groups"]),"tracklets",sum(len(g["tracks"]) for g in result["groups"]),"rejected",len(result["rejected"]))
if __name__=="__main__":main()
