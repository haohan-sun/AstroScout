"""Robust ZTF cutout diagnostics with a Gaussian PSF proxy (not fitted native PSF)."""
from __future__ import annotations
import numpy as np

def normalize_stamp(data):
    x=np.asarray(data,dtype=np.float64)
    if x.ndim!=2 or max(x.shape)>63 or min(x.shape)<15:raise ValueError("invalid stamp shape")
    ok=np.isfinite(x)
    if ok.mean()<.8:raise ValueError("too many invalid pixels")
    v=np.where(ok,x,0.);scale=np.max(np.abs(v))
    if not np.isfinite(scale) or scale<=0:raise ValueError("zero or invalid stamp")
    v=v/scale;n=np.linalg.norm(v)
    if not np.isfinite(n) or n<=0:raise ValueError("invalid norm")
    return np.pad(v/n,[(0,63-v.shape[0]),(0,63-v.shape[1])],constant_values=0).astype(np.float32)

def inspect_difference(data,fwhm_px=2.5):
    """Use local robust noise; distinguish broad PSF from impulse and dipole."""
    x=np.asarray(data,float)
    if x.ndim!=2 or min(x.shape)<21:raise ValueError("invalid stamp shape")
    if not np.isfinite(fwhm_px) or not 1.4<=fwhm_px<=8:raise ValueError("unreliable PSF width")
    yy,xx=np.indices(x.shape);cx=(x.shape[1]-1)/2;cy=(x.shape[0]-1)/2
    xx=xx-cx;yy=yy-cy;rr=np.hypot(xx,yy)
    bg=x[(rr>=9)&(rr<=min(x.shape)/2-1)&np.isfinite(x)]
    if len(bg)<50:raise ValueError("insufficient background")
    med=np.median(bg);noise=1.4826*np.median(np.abs(bg-med))
    if not np.isfinite(noise) or noise<=0:raise ValueError("invalid local noise")
    area=rr<=7;ok=area&np.isfinite(x)
    if ok.sum()<.9*area.sum():raise ValueError("invalid central pixels")
    xx,yy,z=xx[ok],yy[ok],(x[ok]-med)/noise
    plane=np.column_stack([np.ones(len(z)),xx,yy]);sigma=fwhm_px/2.35482
    def fit(extra,positive=False):
        mat=np.column_stack([plane,*extra]);b=np.linalg.lstsq(mat,z,rcond=None)[0]
        if positive and b[-1]<0:return fit([])
        err=z-mat@b;return float(err@err),b
    null,_=fit([]);best=None;dip=float("inf")
    for dx in np.arange(-1.5,1.51,.5):
        for dy in np.arange(-1.5,1.51,.5):
            g=np.exp(-((xx-dx)**2+(yy-dy)**2)/(2*sigma*sigma))
            cost,b=fit([g],True)
            if best is None or cost<best[0]:best=(cost,dx,dy,float(b[-1]) if len(b)==4 else 0.,g)
            dc,_=fit([g*(xx-dx),g*(yy-dy)]);dip=min(dip,dc)
    chi,dx,dy,amp,g=best
    imp=min(fit([np.eye(len(z))[j]],True)[0] for j in np.flatnonzero(xx*xx+yy*yy<=9))
    n=len(z);logn=np.log(n);bic=chi+6*logn
    dn=null+3*logn-bic;di=imp+6*logn-bic;dd=dip+7*logn-bic
    residual=g-plane@np.linalg.lstsq(plane,g,rcond=None)[0];snr=amp*np.linalg.norm(residual)
    status="point_source_supported" if min(dn,di,dd)>6 and snr>=5 and np.hypot(dx,dy)<1.5 else "ambiguous"
    return {"status":status,"gaussian_proxy":True,"snr_proxy":float(snr),"delta_bic_null":float(dn),"delta_bic_impulse":float(di),"delta_bic_dipole":float(dd),"centroid_shift_px":float(np.hypot(dx,dy)),"noise_mad":float(noise),"chi2_dof":float(chi/(n-6))}
