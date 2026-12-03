"""Controlled signal injection into registered real C2 backgrounds.

No added independent targets. The injection uses arbitrary Gaussian PSFs;
the result is not a completeness curve or a real comet population study.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from astroscout.sungrazer import load,register,score_maps,peaks,tracks
from astroscout.sungrazer_stack import StackConfig,shift_and_stack

def evaluate(cube,times,ref,vel,acc,amplitude):
    dt=times-np.median(times);xy=ref+dt[:,None]*vel+.5*dt[:,None]**2*acc
    yy,xx=np.mgrid[:cube.shape[1],:cube.shape[2]]
    bg=np.median(cube,axis=0);d=cube-bg
    scale=1.4826*np.median(abs(d-np.median(d)))
    if not math.isfinite(scale) or scale<=0:raise ValueError("invalid empirical background scale")
    injected=(cube+np.array([amplitude*scale*np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.3**2)) for x,y in xy])).astype(np.float32)
    sm=score_maps(injected)
    peak=map_coordinates(sm,[np.arange(len(xy)),xy[:,1],xy[:,0]],order=1,prefilter=False,cval=np.nan)
    results={}
    # Blind peak extraction and linear linking, with the same reference
    # patch, physical speed cap, and post-hoc geometric match rule.
    start=time.monotonic()
    pts=peaks(injected,threshold=5.,cap=100)
    proposals=tracks(pts,times,max_speed=24.,tolerance=2.5)
    best=None
    for h in proposals:
        pairs=h["hits"];ti=np.array([times[i]-np.median(times) for i,j in pairs])
        coords=np.array([pts[i][j,:2] for i,j in pairs])
        fit=np.linalg.lstsq(np.column_stack((np.ones(len(ti)),ti)),coords,rcond=None)[0]
        pred=fit[0]+dt[:,None]*fit[1]
        dist=np.linalg.norm(pred-xy,axis=1)
        v={"rms_px":float(np.sqrt(np.mean(dist**2))),"within_3px":int(np.sum(dist<=3)),
           "observed_peaks":len(pairs),"matched_observed_peaks":int(sum(np.linalg.norm(pts[i][j,:2]-xy[i])<=3 for i,j in pairs))}
        if best is None or v["rms_px"]<best["rms_px"]:best=v
    results["peak_link"]={"best":best,"recovered":bool(best and best["rms_px"]<=2.5 and best["within_3px"]>=7 and best["matched_observed_peaks"]>=5),
                         "proposals":len(proposals),"seconds":time.monotonic()-start}
    for name,a in (("linear",0.),("quadratic",12.)):
        cfg=StackConfig(max_speed=24,velocity_step=6,max_acceleration=a,acceleration_step=12,threshold=6.5,max_templates=256)
        start=time.monotonic()
        res=shift_and_stack(injected,times,cfg)
        best=None
        for h in res["hypotheses"]:
            pred=np.asarray(h["reference_xy"])+dt[:,None]*np.asarray(h["velocity_px_hour"])+.5*dt[:,None]**2*np.asarray(h["acceleration_px_hour2"])
            dist=np.linalg.norm(pred-xy,axis=1)
            m={"rms_px":float(np.sqrt(np.mean(dist**2))),"within_3px":int(np.sum(dist<=3)),"score":h["score"],"velocity":h["velocity_px_hour"],"acceleration":h["acceleration_px_hour2"]}
            if best is None or m["rms_px"]<best["rms_px"]:best=m
        results[name]={"best":best,"recovered":bool(best and best["rms_px"]<=2.5 and best["within_3px"]>=7),
                       "proposals":len(res["hypotheses"]),"templates":res.get("motion_templates",res.get("velocity_templates")),
                       "seconds":time.monotonic()-start}
    return {"amplitude_raw_mad":amplitude,"background_mad":float(scale),"true_velocity":vel.tolist(),"true_acceleration":acc.tolist(),
            "single_frame_score_at_injected_center":[float(x) if np.isfinite(x) else None for x in peak],
            "results":results}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--fits",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    paths=sorted(a.fits.glob("*.fts"))
    if len(paths)<9:raise ValueError("nine exposures required")
    frames=sorted([load(x,"c2") for x in paths],key=lambda f:f.t)[:9]
    cube,ref,step=register(frames)
    t=np.array([(f.t-ref.t)/3600 for f in frames])
    good=np.isfinite(cube).all(axis=0)
    patches=[(y,x) for y in range(0,good.shape[0]-95,96) for x in range(0,good.shape[1]-95,96) if good[y:y+96,x:x+96].all()]
    if len(patches)<4:raise ValueError("insufficient valid background patches")
    rng=np.random.default_rng(20261203);chosen=[patches[i] for i in rng.choice(len(patches),4,replace=False)]
    out=[]
    for amplitude in (2.,4.,8.):
        for j,(y,x) in enumerate(chosen):
            v=np.array([6.,0.]) if j%2==0 else np.array([0.,6.])
            acc=np.zeros(2) if j<2 else 2*v
            r=evaluate(cube[:,y:y+96,x:x+96],t,np.array([48.,48.]),v,acc,amplitude)
            r["patch_xy"]=[x,y];out.append(r)
            print(amplitude,j,{k:v["recovered"] for k,v in r["results"].items()},flush=True)
    result={"frames":[{"name":f.name,"sha256":f.digest} for f in frames],"analysis_step":step,"trials":out,
            "scope":"Gaussian injection into real registered C2 background, not native instrument photometric calibration or independent recovery"}
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
