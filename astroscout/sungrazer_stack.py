"""Bounded linear shift-and-stack for short, registered coronagraph sequences."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.optimize import minimize
from .sungrazer import score_maps


@dataclass(frozen=True)
class StackConfig:
    max_speed: float = 30.
    velocity_step: float = 6.
    threshold: float = 6.5
    min_frames: int = 5
    max_hypotheses: int = 24
    max_templates: int = 256
    max_pixel_evaluations: int = 1_600_000_000


class StackBudgetError(ValueError):
    """The requested grid cannot be searched within its bounded work budget."""


def _overlap(length, shift):
    if abs(shift) >= length:
        return slice(0, 0), slice(0, 0)
    if shift >= 0:
        return slice(0, length-shift), slice(shift, length)
    return slice(-shift, length), slice(0, length+shift)


def _stack(score, offsets, min_frames):
    shape=score.shape[1:]
    summed=np.zeros(shape,dtype=np.float32)
    largest=np.zeros_like(summed)
    count=np.zeros(shape,dtype=np.uint8)
    positive=np.zeros_like(count)
    for image,(dx,dy) in zip(score,offsets):
        Y,YY=_overlap(shape[0],int(dy))
        X,XX=_overlap(shape[1],int(dx))
        src=image[YY,XX]
        finite=np.isfinite(src)
        v=np.where(finite,src,0)
        summed[Y,X]+=v
        np.maximum(largest[Y,X],v,out=largest[Y,X])
        count[Y,X]+=finite
        positive[Y,X]+=v>0
    keep=(count>=min_frames)&(positive>=min_frames-1)
    return np.where(keep,(summed-largest)/np.sqrt(np.maximum(count.astype(float)-1,1)),-np.inf)


def shift_and_stack(cube, times, config=StackConfig()):
    """Return pixel hypotheses, with locally standardized scores, not detection probabilities.

    Scores accumulate signed residuals along velocity-grid trajectories. Dropping the
    strongest frame and requiring support from several frames protects against single
    impulses. Integer coarse shifts are followed by local bilinear sampling.
    """
    cube=np.asarray(cube)
    times=np.asarray(times,dtype=float)
    if cube.ndim!=3 or len(times)!=len(cube) or len(times)<5 or len(times)>24:
        raise ValueError("expected a compatible cube with 5–24 frames")
    if not np.isfinite(times).all() or (np.diff(times)<=0).any():
        raise ValueError("times must be finite and strictly increasing")
    if (not all(math.isfinite(x) and x>0 for x in (config.max_speed,config.velocity_step,config.threshold))
            or not 5<=config.min_frames<=len(times)
            or not 1<=config.max_hypotheses<=64 or not 1<=config.max_templates<=1024
            or not 1<=config.max_pixel_evaluations<=2_000_000_000):
        raise ValueError("invalid stack configuration")
    extent=config.max_speed/config.velocity_step
    if not math.isfinite(extent):
        raise StackBudgetError("velocity search exceeds template budget")
    n=math.floor(extent)
    if (2*n+1)**2>2*config.max_templates:
        raise StackBudgetError("velocity search exceeds template budget")
    axis=config.velocity_step*np.arange(-n,n+1)
    dt=times-np.median(times)
    span=np.ptp(times)
    grid=[(vx,vy) for vx in axis for vy in axis
          if 3/span<=math.hypot(vx,vy)<=config.max_speed]
    if not grid:
        return {"hypotheses":[],"velocity_templates":0,"reference_hours":float(np.median(times)),
                "report_allowed":False,"state":"insufficient_motion_span"}
    if len(grid)>config.max_templates or len(grid)*cube.size>config.max_pixel_evaluations:
        raise StackBudgetError("velocity search exceeds pixel or template budget")
    score=score_maps(cube)
    coarse=[]
    for vx,vy in grid:
        v=np.array([vx,vy])
        sums=_stack(score,np.rint(dt[:,None]*v),config.min_frames)
        mask=(sums>=config.threshold-.5)&(sums==maximum_filter(sums,size=5))
        y,x=np.where(mask)
        top=np.argsort(-sums[y,x],kind="stable")[:config.max_hypotheses]
        coarse.extend((float(sums[y[i],x[i]]),float(x[i]),float(y[i]),float(vx),float(vy)) for i in top)

    indices=np.arange(len(times),dtype=float)
    def sampled(par):
        x,y,vx,vy=par
        return map_coordinates(score,[indices,y+dt*vy,x+dt*vx],order=1,
                               mode="constant",cval=np.nan,prefilter=False)

    def objective(par):
        vals=sampled(par)
        vals=vals[np.isfinite(vals)]
        if len(vals)<config.min_frames or np.count_nonzero(vals>0)<config.min_frames-1:
            return 1e3
        return -float((vals.sum()-max(vals))/(len(vals)-1)**.5)

    candidates=[]
    width=config.velocity_step
    for _,x,y,vx,vy in sorted(coarse,reverse=True)[:4*config.max_hypotheses]:
        if any(np.linalg.norm(np.array(h["reference_xy"])-[x,y])<=3 and
               np.linalg.norm(np.array(h["velocity_px_hour"])-[vx,vy])<=width for h in candidates):
            continue
        bounds=[(x-1.2,x+1.2),(y-1.2,y+1.2),(vx-width,vx+width),(vy-width,vy+width)]
        start=np.array([x,y,vx,vy])
        sol=minimize(objective,start,method="Powell",bounds=bounds,
                     options={"maxfev":160,"xtol":.08,"ftol":.015})
        refined_speed=float(np.linalg.norm(sol.x[2:]))
        point=sol.x if 3/span<=refined_speed<=config.max_speed and sol.fun<objective(start) else start
        speed=float(np.linalg.norm(point[2:]))
        stat=-objective(point)
        if stat<config.threshold or not 3/span<=speed<=config.max_speed:
            continue
        vals=sampled(point)
        candidates.append({"reference_xy":point[:2].tolist(),"velocity_px_hour":point[2:].tolist(),
                           "score":stat,"frame_indices":np.flatnonzero(np.isfinite(vals)).tolist(),
                           "state":"unverified_stack_hypothesis"})
        if len(candidates)>=config.max_hypotheses:
            break
    return {"hypotheses":sorted(candidates,key=lambda x:-x["score"]),"velocity_templates":len(grid),
            "reference_hours":float(np.median(times)),"report_allowed":False,
            "score_interpretation":"local robust residual heuristic, not calibrated significance"}
