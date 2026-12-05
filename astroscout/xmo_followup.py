"""Xingming local FITS inventory and fixed-position difference photometry.

Coverage is verified from celestial WCS and valid central pixels. Multiple
references to one exposure are not independent epochs. Uncalibrated flux
limits are not AB magnitudes or astrophysical exclusions.
"""
from __future__ import annotations
import hashlib
import math
import re
from pathlib import Path
from collections import defaultdict
from .review_agent import atomic,read

SUFFIX=re.compile(r"\.(fits?|fts)(\.gz|\.fz)?$|\.fz$",re.I)

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def frame_header(path):
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.time import Time
    import numpy as np
    h=fits.getheader(path)
    w=WCS(h).celestial
    if not w.has_celestial or not np.isfinite(w.pixel_scale_matrix).all() or abs(np.linalg.det(w.pixel_scale_matrix))<=0:
        raise ValueError("no celestial WCS")
    if min(int(h["NAXIS1"]),int(h["NAXIS2"]))<32:
        raise ValueError("invalid image dimensions")
    if not h.get("DATE-OBS"):
        raise ValueError("no observation time")
    date=Time(h["DATE-OBS"],scale="utc")
    time_conflict=False;corroborating=[];sentinels=[];conflicts=[]
    # HMT sets MJD-OBS=0 in actual science headers while JD and JD-OBS
    # retain the exposure epoch. Only treat zero as missing when a valid
    # independent absolute JD field corroborates DATE-OBS.
    for k,expected in (("JD",float(date.jd)),("JD-OBS",float(date.jd)),("MJD-OBS",float(date.mjd))):
        if h.get(k) is None:continue
        try:value=float(h[k])
        except (ValueError,TypeError):conflicts.append(k);continue
        if k=="MJD-OBS" and value==0:sentinels.append(k);continue
        if not math.isfinite(value) or abs(expected-value)*86400>2:conflicts.append(k)
        else:corroborating.append(k)
    if sentinels and not corroborating:conflicts.extend(sentinels)
    if str(h.get("TIMESYS","UTC")).strip().upper() not in ("UTC","UT"):conflicts.append("TIMESYS")
    time_conflict=bool(conflicts)
    return {"path":str(path),"utc":date.isot,"mjd":float(date.mjd),"time_conflict":time_conflict,
        "time_evidence":{"corroborating":corroborating,"missing_sentinels":sentinels,"conflicts":conflicts},
        "object":str(h.get("OBJECT","")).strip().casefold(),"filter":str(h.get("FILTER") or "").strip().casefold(),
        "instrument":str(h.get("INSTRUME") or "").strip(),"telescope":str(h.get("TELESCOP") or "").strip(),
        "kind":str(h.get("IMAGETYP") or "").strip().lower(),"size":[int(h["NAXIS2"]),int(h["NAXIS1"])],
        "wcs":w.to_header_string()}

def inventory(root,max_frames=2000):
    root=Path(root).resolve()
    files=[]
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root) and SUFFIX.search(p.name):
            files.append(p)
    files.sort(key=lambda p:(p.stat().st_mtime,str(p)),reverse=True)
    rows=[];errors=[]
    for p in files[:max_frames]:
        try:
            f=frame_header(p)
            if f["kind"] and "light" not in f["kind"] and "science" not in f["kind"]:
                continue
            rows.append(f)
        except Exception as e:
            errors.append({"path":str(p),"state":"unavailable","error":type(e).__name__})
    return {"frames":rows,"errors":errors,"files_seen":len(files),"truncated":len(files)>max_frames}

def covers(frame,ra,dec,margin=16):
    from astropy.wcs import WCS
    from astropy.io.fits import Header
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    w=WCS(Header.fromstring(frame["wcs"])).celestial
    x,y=w.world_to_pixel(SkyCoord(ra*u.deg,dec*u.deg,frame="icrs"))
    h,width=frame["size"]
    return bool(math.isfinite(x) and math.isfinite(y) and margin<=x<width-margin and margin<=y<h-margin)

def pairs(frames,ra,dec,*,max_pairs=4):
    relevant=[x for x in frames if covers(x,ra,dec)]
    relevant.sort(key=lambda r:r["mjd"],reverse=True)
    output=[]
    seen=set()
    for sci in relevant:
        for ref in relevant:
            # Match instrument, telescope and passband; unknown filter stays explicit.
            if ref["mjd"]>=sci["mjd"]-.25 or not sci["instrument"] or not sci["telescope"]:
                continue
            if any(sci[k]!=ref[k] for k in ("instrument","telescope","filter")):
                continue
            key=(sci["path"],ref["path"])
            if key in seen:continue
            seen.add(key);output.append((sci,ref))
            if len(output)>=max_pairs:
                return output,len(relevant)
    return output,len(relevant)

def forced(result,ra,dec):
    import numpy as np
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from scipy.ndimage import map_coordinates
    if result.wcs is None or not result.wcs.has_celestial:
        raise ValueError("no output WCS")
    x,y=result.wcs.world_to_pixel(SkyCoord(ra*u.deg,dec*u.deg,frame="icrs"))
    x,y=float(x),float(y)
    psf=np.asarray(result.psf,float); cy,cx=(np.array(psf.shape)-1)/2
    rad=min(12,int(min(cx,cy))+2)
    if rad<3 or x<rad+1 or y<rad+1 or x>=result.difference.shape[1]-rad-1 or y>=result.difference.shape[0]-rad-1:
        return {"state":"outside_valid_coverage"}
    xx,yy=np.meshgrid(np.arange(round(x)-rad,round(x)+rad+1),np.arange(round(y)-rad,round(y)+rad+1))
    dx=xx-x;dy=yy-y
    image=result.difference[yy,xx]; var=result.variance[yy,xx]
    mask=result.mask[yy,xx] | ~np.isfinite(image) | ~np.isfinite(var) | (var<=0)
    core=np.hypot(dx,dy)<=2
    if mask[core].any() or (~mask).sum()<.8*mask.size:
        return {"state":"masked_or_invalid_coverage"}
    template=map_coordinates(psf,[cy+dy,cx+dx],order=3,mode="constant",cval=0.)
    if not np.isfinite(template).all() or template.sum()<=0:
        raise ValueError("invalid difference PSF")
    ok=~mask; sd=np.sqrt(var[ok])
    mat=np.column_stack((np.ones(ok.sum()),dx[ok],dy[ok],template[ok]))
    aw=mat/sd[:,None];b=image[ok]/sd
    if np.linalg.matrix_rank(aw)!=4:
        raise ValueError("degenerate forced fit")
    beta=np.linalg.lstsq(aw,b,rcond=None)[0]
    covariance=np.linalg.inv(aw.T@aw)
    error=float(np.sqrt(covariance[-1,-1]))*float(result.metadata.get("score_noise_inflation",1))
    if not math.isfinite(error) or error<=0:
        raise ValueError("invalid photometric uncertainty")
    flux=float(beta[-1]);snr=flux/error
    return {"state":"measured","x":x,"y":y,"flux_counts":flux,"error_counts":error,"snr":snr,
            "limiting_flux_5sigma_counts":5*error,
            "chi2_dof":float(np.sum((aw@beta-b)**2)/(len(b)-4)),
            "photometry_scope":"fixed position; difference counts, not calibrated AB magnitude"}

def examine_pair(science,reference,ra,dec):
    from .pipeline import run_pipeline
    from dataclasses import asdict
    s,r=Path(science["path"]),Path(reference["path"])
    if not s.is_file() or not r.is_file():
        return {"state":"unavailable","reason":"file_missing"}
    hs,hr=sha_file(s),sha_file(r)
    if hs==hr:
        return {"state":"invalid_pair","reason":"duplicate_bytes"}
    result=run_pipeline(s,r,method="zogy",threshold=5.,max_candidates=300)
    phot=forced(result,ra,dec)
    meta=result.metadata
    # Registration and unknown calibration are reported, not silently treated as valid.
    rms=meta.get("registration_rms_pixels")
    match=meta.get("registration_matched_stars")
    valid_registration=bool(isinstance(rms,(float,int)) and rms<=.8 and isinstance(match,int) and match>=5)
    return {"state":phot["state"],"science_sha256":hs,"reference_sha256":hr,
            "science_utc":science["utc"],"reference_utc":reference["utc"],
            "science_time_conflict":science["time_conflict"],"reference_time_conflict":reference["time_conflict"],
            "filter_verified":bool(science["filter"] and science["filter"]==reference["filter"]),
            "registration_verified":valid_registration,"registration_rms_px":rms,"matched_stars":match,
            "photometry":phot,"science_path":str(s),"reference_path":str(r),
            "scope":"local archived exposures only; no global no-detection claim"}

class LocalXMO:
    def __init__(self,root,state,max_frames=2000,max_pairs=3):
        self.root=Path(root).resolve()
        self.state=Path(state)
        self.max_pairs=max_pairs
        self.inventory=inventory(self.root,max_frames)
    def review(self,alias,ra,dec):
        from .candidate_review import ALIAS
        if not ALIAS.fullmatch(alias):raise ValueError("invalid alias")
        chosen,count=pairs(self.inventory["frames"],ra,dec,max_pairs=self.max_pairs)
        records=[]
        for sci,ref in chosen:
            try:
                a,b=Path(sci["path"]),Path(ref["path"])
                if not all(p.resolve().is_relative_to(self.root) for p in (a,b)):
                    raise ValueError("unsafe image path")
                hs,hr=sha_file(a),sha_file(b)
                key=hashlib.sha256(f"{hs}:{hr}:{ra:.10f}:{dec:.10f}".encode()).hexdigest()
                path=self.state/alias/(key+".json")
                prior=read(path) if path.is_file() else {}
                if prior.get("state")=="measured" and prior.get("science_sha256")==hs and prior.get("reference_sha256")==hr:
                    records.append(prior);continue
                result=examine_pair(sci,ref,ra,dec)
                atomic(path,result)
                records.append(result)
            except Exception as e:
                records.append({"state":"unavailable","error":type(e).__name__})
        measured=[r for r in records if r["state"]=="measured"]
        return {"state":"local_measurements" if measured else "no_verified_local_measurements",
                "covered_frames":count,"attempted_pairs":len(records),"measured_pairs":len(measured),
                "independent_exposures":len({r["science_sha256"] for r in measured}),
                "inventory_truncated":self.inventory["truncated"],"response":records,
                "scope":"bounded local FITS reanalysis; never an exclusion"}
