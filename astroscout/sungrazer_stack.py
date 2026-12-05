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
    max_grid_drift_px: float | None = None
    max_acceleration: float = 0.
    acceleration_step: float = 12.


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
    if cube.ndim!=3 or len(times)!=len(cube) or len(times)<4 or len(times)>24:
        raise ValueError("expected a compatible cube with 4–24 frames")
    if not np.isfinite(times).all() or (np.diff(times)<=0).any():
        raise ValueError("times must be finite and strictly increasing")
    if (not all(math.isfinite(x) and x>0 for x in (config.max_speed,config.velocity_step,config.threshold))
            or not 4<=config.min_frames<=len(times)
            or not 1<=config.max_hypotheses<=64 or not 1<=config.max_templates<=1024
            or not 1<=config.max_pixel_evaluations<=2_000_000_000):
        raise ValueError("invalid stack configuration")
    if not math.isfinite(config.max_acceleration) or config.max_acceleration<0 or not math.isfinite(config.acceleration_step) or config.acceleration_step<=0:
        raise ValueError("invalid acceleration grid")
    dt=times-np.median(times)
    span=np.ptp(times)
    spacing=config.velocity_step
    if config.max_grid_drift_px is not None:
        tol=config.max_grid_drift_px
        if not math.isfinite(tol) or tol<=0:raise ValueError("invalid grid drift")
        spacing=min(spacing,math.sqrt(2)*tol/np.max(np.abs(dt)))
    extent=config.max_speed/spacing
    if not math.isfinite(extent):
        raise StackBudgetError("velocity search exceeds template budget")
    n=math.floor(extent)
    if (2*n+1)**2>2*config.max_templates:
        raise StackBudgetError("velocity search exceeds template budget")
    axis=spacing*np.arange(-n,n+1)
    grid=[(vx,vy) for vx in axis for vy in axis
          if 3/span<=math.hypot(vx,vy)<=config.max_speed]
    if not grid:
        return {"hypotheses":[],"velocity_templates":0,"reference_hours":float(np.median(times)),
                "report_allowed":False,"state":"insufficient_motion_span"}
    an=math.floor(config.max_acceleration/config.acceleration_step)
    if (2*an+1)**2>2*config.max_templates:
        raise StackBudgetError("acceleration grid exceeds template budget")
    aa=config.acceleration_step*np.arange(-an,an+1)
    accelerations=[(ax,ay) for ax in aa for ay in aa if math.hypot(ax,ay)<=config.max_acceleration]
    templates=[(vx,vy,ax,ay) for vx,vy in grid for ax,ay in accelerations
               if max(math.hypot(vx+ax*dt[0],vy+ay*dt[0]),math.hypot(vx+ax*dt[-1],vy+ay*dt[-1]))<=config.max_speed]
    if len(templates)>config.max_templates or len(templates)*cube.size>config.max_pixel_evaluations:
        raise StackBudgetError("velocity search exceeds pixel or template budget")
    score=score_maps(cube)
    coarse=[]
    for vx,vy,ax,ay in templates:
        v=np.array([vx,vy]);a=np.array([ax,ay])
        sums=_stack(score,np.rint(dt[:,None]*v+.5*dt[:,None]**2*a),config.min_frames)
        mask=(sums>=config.threshold-.5)&(sums==maximum_filter(sums,size=5))
        y,x=np.where(mask)
        top=np.argsort(-sums[y,x],kind="stable")[:config.max_hypotheses]
        coarse.extend((float(sums[y[i],x[i]]),float(x[i]),float(y[i]),float(vx),float(vy),float(ax),float(ay)) for i in top)

    indices=np.arange(len(times),dtype=float)
    def sampled(par):
        x,y,vx,vy=par[:4]
        ax,ay=par[4:] if len(par)==6 else (0.,0.)
        return map_coordinates(score,[indices,y+dt*vy+.5*dt**2*ay,x+dt*vx+.5*dt**2*ax],order=1,
                               mode="constant",cval=np.nan,prefilter=False)

    def objective(par):
        vals=sampled(par)
        vals=vals[np.isfinite(vals)]
        if len(vals)<config.min_frames or np.count_nonzero(vals>0)<config.min_frames-1:
            return 1e3
        return -float((vals.sum()-max(vals))/(len(vals)-1)**.5)

    candidates=[]
    width=spacing
    for _,x,y,vx,vy,ax,ay in sorted(coarse,reverse=True)[:4*config.max_hypotheses]:
        if any(np.linalg.norm(np.array(h["reference_xy"])-[x,y])<=3 and
               np.linalg.norm(np.array(h["velocity_px_hour"])-[vx,vy])<=width and
               np.linalg.norm(np.array(h["acceleration_px_hour2"])-[ax,ay])<=config.acceleration_step/2 for h in candidates):
            continue
        bounds=[(x-1.2,x+1.2),(y-1.2,y+1.2),(vx-width,vx+width),(vy-width,vy+width)]
        start=np.array([x,y,vx,vy])
        if config.max_acceleration>0:
            start=np.r_[start,ax,ay]
            aw=config.acceleration_step
            bounds.extend([(max(-config.max_acceleration,ax-aw),min(config.max_acceleration,ax+aw)),
                           (max(-config.max_acceleration,ay-aw),min(config.max_acceleration,ay+aw))])
        def admissible(par):
            v=par[2:4];a=par[4:] if len(par)==6 else np.zeros(2)
            return (3/span<=np.linalg.norm(v)<=config.max_speed and np.linalg.norm(a)<=config.max_acceleration
                    and max(np.linalg.norm(v+a*dt[0]),np.linalg.norm(v+a*dt[-1]))<=config.max_speed)
        sol=minimize(objective,start,method="Powell",bounds=bounds,
                     options={"maxfev":160,"xtol":.08,"ftol":.015})
        point=sol.x if admissible(sol.x) and sol.fun<objective(start) else start
        stat=-objective(point)
        if stat<config.threshold or not admissible(point):
            continue
        vals=sampled(point)
        def trimmed(values,min_count):
            v=values[np.isfinite(values)]
            if len(v)<min_count or np.count_nonzero(v>0)<min_count-1:return None
            return float((v.sum()-max(v))/math.sqrt(len(v)-1))
        leave=[]
        for i in range(len(vals)):
            if np.isfinite(vals[i]):
                leave.append({"frame_index":i,"score":trimmed(np.delete(vals,i),config.min_frames)})
        candidates.append({"reference_xy":point[:2].tolist(),"velocity_px_hour":point[2:4].tolist(),
                           "acceleration_px_hour2":point[4:].tolist() if len(point)==6 else [0.,0.],
                           "score":stat,"frame_indices":np.flatnonzero(np.isfinite(vals)).tolist(),
                           "positive_frame_indices":np.flatnonzero(np.isfinite(vals)&(vals>0)).tolist(),
                           "frame_scores":[float(v) if np.isfinite(v) else None for v in vals],
                           "leave_one_frame_out_fixed_trajectory":leave,
                           "state":"unverified_stack_hypothesis"})
        if len(candidates)>=config.max_hypotheses:
            break
    return {"hypotheses":sorted(candidates,key=lambda x:-x["score"]),"velocity_templates":len(grid),"motion_templates":len(templates),
            "acceleration_templates":len(accelerations),"max_acceleration_px_hour2":config.max_acceleration,
            "state":"bounded_screening","candidate_cap_reached":len(candidates)>=config.max_hypotheses,
            "coarse_proposals":len(coarse),"refinement_proposal_cap":4*config.max_hypotheses,
            "reference_hours":float(np.median(times)),"report_allowed":False,
            "grid_spacing_px_hour":float(spacing),
            "interior_grid_max_displacement_px":float(spacing/np.sqrt(2)*np.max(np.abs(dt))),
            "max_speed_px_hour":config.max_speed,
            "search_complete":False,
            "score_interpretation":"local robust residual heuristic, not calibrated significance"}
