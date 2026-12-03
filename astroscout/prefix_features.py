"""Causal statistical light-curve features, without later flux values.

These are general-purpose variability descriptors, not a reproduction of
any published classifier. All time/error metadata are assumed available
in the retrospective prefix experiment.
"""
import numpy as np
import math

def features(anchor,prior):
    x=np.asarray(prior,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<6 or not np.all(np.isfinite(x)) or np.any(x[:,2]<=0):
        raise ValueError("invalid history")
    t,y,e=map(float,anchor)
    if not all(map(math.isfinite,(t,y,e))) or e<=0 or np.any(np.diff(x[:,0])<=0) or x[-1,0]>=t:
        raise ValueError("invalid chronological prefix")
    scale=np.median(x[:,2]);v=x[:,1]/scale;sig=x[:,2]/scale
    dt=x[:,0]-x[-1,0];dt=dt/max(1.,-dt[0])
    w=1/sig**2;mu=np.average(v,weights=w)
    d=v-mu;var=np.mean(d*d)
    denom=np.sum(w*(dt-np.average(dt,weights=w))**2)
    slope=np.sum(w*(dt-np.average(dt,weights=w))*d)/max(denom,1e-12)
    q=np.quantile(v,[.1,.25,.5,.75,.9]);std=np.std(v)
    z=(v-mu)/sig
    values=[
        (y/scale-mu)/math.hypot(e/scale,1/math.sqrt(w.sum())),
        np.sum(z*z)/(len(v)-1),std,np.median(np.abs(v-q[2])),
        q[4]-q[0],q[3]-q[1],np.max(v)-np.min(v),slope,
        np.mean(np.abs(z))/max(np.sqrt(np.mean(z*z)),1e-12),
        np.mean(np.diff(v)**2)/max(var,1e-12),
        np.mean(d[1:]*d[:-1])/max(var,1e-12),
        np.mean((v-q[2])**3)/max(std**3,1e-12),
        np.mean((v-q[2])**4)/max(std**4,1e-12),
        np.max(np.abs(z)),np.mean(np.abs(z)>3),np.mean(z>3),
        (v[-1]-mu), (y/scale-v[-1])/math.hypot(e/scale,sig[-1]),
        t-x[-1,0],np.median(np.diff(x[:,0])),np.max(np.diff(x[:,0])),
        e/scale,scale,mu]
    if not np.all(np.isfinite(values)):raise ValueError("nonfinite features")
    return [float(v) for v in values]
