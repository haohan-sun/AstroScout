"""Cadence-aware, mask-compatible encoding of irregular optical light curves.

Time kernels operate only on the observations explicitly supplied to a group.
They are deterministic basis features, not a trained Transformer.
"""
from __future__ import annotations
import numpy as np

# (relative time centres, bandwidth days)
WINDOWS={
 "early":((.25,1.,2.,3.),(.65,.75,.9,1.)),
 "history":((-75.,-45.,-20.,-5.),(18.,15.,9.,4.)),
 "later":((5.,10.,17.,26.),(2.5,4.,5.,5.)),
}

def temporal_features(times,mags,errors,limits,window):
    """Eight local features per centre: detected weight, weighted magnitude,
    standard error, time offset, local slope, slope uncertainty, upper-limit
    weight and mean upper-limit magnitude. Empty support is explicitly masked.
    limits is an N x 2 [relative day, limiting magnitude] array.
    """
    t,m,e=(np.asarray(a,dtype=float) for a in (times,mags,errors))
    if t.shape!=m.shape or t.shape!=e.shape:raise ValueError("incompatible photometry")
    good=np.isfinite(t)&np.isfinite(m)&np.isfinite(e)&(e>0)
    t,m,e=t[good],m[good],e[good]
    lim=np.asarray(limits,dtype=float).reshape(-1,2)
    lim=lim[np.isfinite(lim).all(axis=1)]
    out=[]
    for centre,width in zip(*WINDOWS[window]):
        k=np.exp(-.5*((t-centre)/width)**2)
        k=np.where(np.abs(t-centre)<=2.5*width,k,0)
        w=k/(e**2+.03**2)
        if w.sum()>0:
            s=w.sum();mu=np.dot(w,m)/s;tm=np.dot(w,t)/s
            denom=np.dot(w,(t-tm)**2)
            slope=np.dot(w,(t-tm)*(m-mu))/denom if denom>1e-8 else np.nan
            slope_err=np.sqrt(1/denom) if denom>1e-8 else np.nan
            # Relative weights used for descriptive features, not a calibrated likelihood.
            out.extend([np.log1p(k.sum()),mu,np.sqrt(1/s),tm-centre,slope,slope_err])
        else:out.extend([0.,np.nan,np.nan,np.nan,np.nan,np.nan])
        kl=np.exp(-.5*((lim[:,0]-centre)/width)**2)
        kl=np.where(np.abs(lim[:,0]-centre)<=2.5*width,kl,0)
        out.extend([np.log1p(kl.sum()),np.dot(kl,lim[:,1])/kl.sum() if kl.sum()>0 else np.nan])
    return np.array(out,np.float32)
