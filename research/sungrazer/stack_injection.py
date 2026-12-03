"""Compare blind local track detection on injected public coronagraph backgrounds."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import tracemalloc
import warnings

import numpy as np

from astroscout.sungrazer import load, peaks, register, tracks
from astroscout.sungrazer_stack import StackConfig, shift_and_stack


def trials(source, camera):
    paths=sorted([*source.glob("*.fits"),*source.glob("*.fts")])
    frames=[load(path,camera) for path in paths]
    groups={}
    for frame in frames:
        groups.setdefault(frame.group, []).append(frame)
    frames=sorted(max(groups.values(),key=len),key=lambda frame:frame.t)
    counts={f.t:sum(g.t==f.t for g in frames) for f in frames}
    frames=[f for f in frames if counts[f.t]==1]
    cube, _, pixel_step=register(frames)
    t=np.array([(f.t-frames[0].t)/3600 for f in frames])
    midpoint=np.median(t)
    config=StackConfig(max_speed=12, velocity_step=3)
    rng=np.random.default_rng(44842)
    half=32
    yy,xx=np.mgrid[0:2*half,0:2*half]
    locations=[]
    for _ in range(2000):
        x=int(rng.integers(half,cube.shape[2]-half))
        y=int(rng.integers(half,cube.shape[1]-half))
        background=cube[:,y-half:y+half,x-half:x+half]
        if np.isfinite(background).mean()>=.985 and all(np.hypot(x-a,y-b)>64 for a,b in locations):
            locations.append((x,y))
        if len(locations)==8:
            break
    if len(locations)!=8:
        raise ValueError(f"insufficient eligible public background windows for {camera}")
    output=[]
    for x,y in locations:
        background=cube[:,y-half:y+half,x-half:x+half]
        rms=np.nanmedian(abs(np.diff(background,axis=0)))*1.4826/np.sqrt(2)
        for level in (0,2,4,8,16):
            position=np.array([half+.27,half-.36])
            velocity=np.array([6.7,-4.25])
            target=position+(t-midpoint)[:,None]*velocity
            injected=background.copy()
            for i,(tx,ty) in enumerate(target):
                if i!=len(t)//2:
                    injected[i]+=level*rms*np.exp(-.5*((xx-tx)**2+(yy-ty)**2)/1.1**2)
            tracemalloc.start()
            begin=time.perf_counter()
            pts=peaks(injected)
            linked=tracks(pts,t,max_speed=12,min_speed=.7)
            baseline_seconds=time.perf_counter()-begin
            _,baseline_bytes=tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            begin=time.perf_counter()
            stacked=shift_and_stack(injected,t,config)["hypotheses"]
            stack_seconds=time.perf_counter()-begin
            _,stack_bytes=tracemalloc.get_traced_memory()
            tracemalloc.stop()
            base_hit=any(np.median([np.linalg.norm(pts[i][j,:2]-target[i]) for i,j in r["hits"]])<=2.0 for r in linked)
            stack_hit=any(np.max(np.linalg.norm(np.asarray(r["reference_xy"])+
                              (t-midpoint)[:,None]*r["velocity_px_hour"]-target,axis=1))<=2.0 for r in stacked)
            output.append(dict(x=x,y=y,level=level,baseline_hit=bool(base_hit),stack_hit=bool(stack_hit),
                               baseline_candidates=len(linked),stack_candidates=len(stacked),
                               baseline_seconds=baseline_seconds,stack_seconds=stack_seconds,
                               baseline_peak_traced_bytes=baseline_bytes,stack_peak_traced_bytes=stack_bytes))
    return dict(camera=camera,analysis_pixel_step=pixel_step,frame_hashes=[f.digest for f in frames],
                utc=[datetime.fromtimestamp(f.t,timezone.utc).isoformat() for f in frames],trials=output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result=[trials(args.input/camera,camera) for camera in ("c3","ccor2")]
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
