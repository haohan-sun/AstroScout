"""Local image evidence and pre-discovery forced-photometry checks."""
from __future__ import annotations
from collections import defaultdict
from math import log
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from .transient_search import number

def fit_stamp(image, variance, psf, center, radius=7):
    image=np.asarray(image,float); variance=np.asarray(variance,float); psf=np.asarray(psf,float)
    if image.ndim!=2 or image.shape!=variance.shape or psf.ndim!=2 or not np.isfinite(psf).all() or psf.sum()<=0:
        raise ValueError("invalid image, variance, or PSF")
    yy,xx=np.indices(image.shape); x=xx-center[0]; y=yy-center[1]
    ok=(np.hypot(x,y)<=radius)&np.isfinite(image)&np.isfinite(variance)&(variance>0)
    if ok.sum()<30: raise ValueError("insufficient valid pixels")
    x=x[ok]; y=y[ok]; v=image[ok]; sd=np.sqrt(variance[ok])
    design=np.column_stack((np.ones(len(v)),x,y)); cy,cx=(np.array(psf.shape)-1)/2
    def model(dx,dy):
        return map_coordinates(psf,[cy+y-dy,cx+x-dx],order=3,mode="constant",cval=0.)
    def fit(cols,positive=False):
        mat=np.column_stack((design,*cols))
        beta=np.linalg.lstsq(mat/sd[:,None],v/sd,rcond=None)[0]
        if positive and beta[-1]<0:
            beta=np.r_[np.linalg.lstsq(design/sd[:,None],v/sd,rcond=None)[0],0.]
        return (mat@beta-v)/sd,beta
    q0,_=fit([]); chi0=float(q0@q0)
    p=least_squares(lambda a:fit([model(*a)],True)[0],[0,0],bounds=(-2,2)).x
    q,b=fit([model(*p)],True); chi=float(q@q)
    impulses=[]
    for i in np.flatnonzero(x*x+y*y<9):
        a=np.zeros(len(v));a[i]=1
        z,_=fit([a],True);impulses.append(float(z@z))
    def dipole(a):
        dx,dy=a
        return [(model(dx+.1,dy)-model(dx-.1,dy))/.2,
                (model(dx,dy+.1)-model(dx,dy-.1))/.2]
    d=least_squares(lambda a:fit(dipole(a))[0],[0,0],bounds=(-2,2))
    n=len(v); bic=lambda ch,k:ch+k*log(n)
    ps=bic(chi,6)
    delta_null=bic(chi0,3)-ps
    delta_imp=min((bic(c,6) for c in impulses),default=float("inf"))-ps
    delta_dip=bic(float(d.fun@d.fun),7)-ps
    shift=float(np.linalg.norm(p))
    status="point_source_supported" if b[-1]>0 and min(delta_null,delta_imp,delta_dip)>6 and shift<1.5 else "ambiguous"
    return dict(status=status,n_pixels=n,flux=float(b[-1]),centroid_shift_px=shift,
                chi2_dof=chi/(n-6),delta_bic_null=delta_null,
                delta_bic_impulse=delta_imp,delta_bic_dipole=delta_dip)

def inspect_fits(path):
    with fits.open(path,memmap=False) as h:
        im=np.asarray(h[0].data,float)
        if im.ndim!=2:raise ValueError("not a 2-D stamp")
        center=(h[0].header.get("CRPIX1",(im.shape[1]+1)/2)-1,
                h[0].header.get("CRPIX2",(im.shape[0]+1)/2)-1)
        result=fit_stamp(im,h["UNCERT"].data,h["PSFIMAGE"].data,center)
        if "MASKPLANE" in h:
            yy,xx=np.indices(im.shape); core=np.hypot(xx-center[0],yy-center[1])<2
            result["core_mask_values"]=sorted(set(map(int,np.asarray(h["MASKPLANE"].data)[core])))
        return result

def forced_history(rows,first_mjd):
    """Only actual earlier measurements count; missing data never become nondetections."""
    result={"rows":len(rows),"pre_first_rows":0,"earlier_positive":0,"earlier_negative":0,
            "nondetection_limits":[],"status":"no_pre_discovery_coverage"}
    seen=set()
    for r in rows:
        key=r.get("r:diaForcedSourceId")
        if key is None or str(key) in seen:continue
        seen.add(str(key))
        t,f,e=(number(r.get("r:"+k)) for k in ("midpointMjdTai","psfFlux","psfFluxErr"))
        if t is None or f is None or e is None or e<=0 or t>=first_mjd:continue
        result["pre_first_rows"]+=1
        if f/e>=5:result["earlier_positive"]+=1
        elif f/e<=-5:result["earlier_negative"]+=1
        elif abs(f/e)<3:
            result["nondetection_limits"].append(dict(mjd_tai=t,band=r.get("r:band"),limiting_ab=31.4-2.5*np.log10(5*e)))
    if result["pre_first_rows"]:
        result["status"]="earlier_signal_review" if result["earlier_positive"] or result["earlier_negative"] else "earlier_coverage"
    return result

def combine_image_evidence(items):
    good=[x for x in items if x.get("status")=="point_source_supported"]
    # One vote per visit, not per cutout or broker.
    visits={str(x.get("visit")) for x in good if x.get("visit") is not None}
    nights={str(x.get("night")) for x in good if x.get("night") is not None}
    return dict(checked=len(items),supported=len(good),independent_visits=len(visits),supported_nights=len(nights),
                state="multi_night_point_source" if len(nights)>=2 else "point_source" if good else "unverified_or_ambiguous")

