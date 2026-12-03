"""Bounded beam association for moving coronagraph sources."""
import math
import numpy as np
from scipy.spatial import cKDTree

def beam_tracks(points,times,*,max_speed=120.,max_acceleration=40.,tolerance=3.,
                min_hits=5,max_missed=2,beam_width=4,branch_width=3,seed_cap=1200,candidate_cap=128,ranked_budget=False):
    times=np.asarray(times,float)
    if not 5<=len(times)<=24 or len(points)!=len(times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError("invalid sequence")
    if not all(math.isfinite(x) and x>0 for x in (max_speed,max_acceleration,tolerance)) or not 1<=beam_width<=8 or not 1<=branch_width<=4 or not 0<=max_missed<=2 or not 5<=min_hits<=len(times) or not 1<=seed_cap<=20000 or not 1<=candidate_cap<=512:
        raise ValueError("invalid search parameters")
    pts=[np.asarray(x,float).reshape(-1,3) for x in points]
    if any(not np.isfinite(x).all() or len(x)>3000 for x in pts):raise ValueError("invalid points")
    trees=[cKDTree(x[:,:2]) if len(x) else None for x in pts]
    seeds=[];raw_pairs=0
    for i in range(len(pts)-min_hits+1):
        for j in range(i+1,min(i+max_missed+2,len(pts))):
            dt=times[j]-times[i]
            if dt>1 or trees[j] is None:continue
            for k,x in enumerate(pts[i]):
                for m in sorted(trees[j].query_ball_point(x[:2],max_speed*dt)):
                    raw_pairs+=1
                    if raw_pairs>150000:
                        return {"state":"budget_exceeded","reason":"raw_pair_cap","tracks":[],"raw_pairs":raw_pairs}
                    y=pts[j][m];velocity=(y[:2]-x[:2])/dt
                    # A third support must be geometrically reachable within
                    # the allowed missed-frame budget. Use acceleration plus
                    # centroid tolerance as a loose prediction radius.
                    ranks=[]
                    for q in range(j+1,min(i+max_missed+3,len(pts))):
                        h=times[q]-times[j]
                        if h>1 or trees[q] is None:continue
                        pred=y[:2]+velocity*h
                        dist,idx=trees[q].query(pred)
                        rad=2*tolerance+.5*max_acceleration*h*(h+dt)
                        if dist<=rad:ranks.append((float(dist/rad)-.025*float(min(x[2],y[2],pts[q][idx,2])),q))
                    if not ranks:continue
                    seeds.append((min(ranks),((i,k),(j,m))))
                    if not ranked_budget and len(seeds)>seed_cap:
                        return {"state":"budget_exceeded","reason":"seed_cap","tracks":[],"seeds":len(seeds)}
    total_seeds=len(seeds)
    seeds=[h for _,h in sorted(seeds)[:seed_cap]]
    def fit(h):
        ix=np.array([i for i,j in h]);t=times[ix]-times[ix[0]]
        xy=np.array([pts[i][j,:2] for i,j in h])
        # Quadratic fit only after 4 observed epochs. Bound acceleration;
        # penalize the extra parameters so a flexible path cannot always win.
        d=np.column_stack((np.ones(len(t)),t))
        b=np.linalg.lstsq(d,xy,rcond=None)[0]
        rms=float(np.sqrt(np.mean(np.sum((xy-d@b)**2,axis=1))))
        acc=np.zeros(2)
        if len(h)>=4 and np.ptp(t)>=.4:
            d2=np.column_stack((d,.5*t*t));q=np.linalg.lstsq(d2,xy,rcond=None)[0]
            r2=float(np.sqrt(np.mean(np.sum((xy-d2@q)**2,axis=1))))
            if np.linalg.norm(q[2])<=max_acceleration and r2+.2<rms:
                b=q[:2];acc=q[2];rms=r2
        if max(np.linalg.norm(b[1]),np.linalg.norm(b[1]+acc*t[-1]))>max_speed:return None
        if rms>tolerance:return None
        return b,acc,rms
    out={};pruned=0
    for seed in seeds:
        beam=[seed];best=[]
        for q in range(seed[-1][0]+1,len(pts)):
            nxt=[]
            for h in beam:
                if len(h)>=min_hits:best.append(h)
                missing=q-h[0][0]-len(h)
                if missing>max_missed or times[q]-times[h[-1][0]]>1:continue
                f=fit(h)
                if f is None:continue
                b,a,_=f;dt=times[q]-times[h[0][0]]
                pred=b[0]+b[1]*dt+.5*a*dt**2
                # Bound possible acceleration before enough epochs to fit it.
                gap=times[q]-times[h[-1][0]]
                rad=tolerance+min(4.,.5*max_acceleration*gap**2)
                if trees[q] is not None:
                    ix=trees[q].query_ball_point(pred,rad)
                    ix=sorted(ix,key=lambda j:(np.linalg.norm(pts[q][j,:2]-pred),-pts[q][j,2],j))
                    pruned+=max(0,len(ix)-branch_width)
                    nxt.extend(h+((q,j),) for j in ix[:branch_width])
                if missing<max_missed:nxt.append(h)
            ranked=[]
            for h in set(nxt):
                f=fit(h)
                if f is not None:
                    miss=q-h[0][0]+1-len(h)
                    ranked.append(((-len(h),f[2]+.3*miss,h),h))
            ranked.sort()
            pruned+=max(0,len(ranked)-beam_width)
            beam=[h for _,h in ranked[:beam_width]]
            if not beam:break
        best.extend(h for h in beam if len(h)>=min_hits)
        for h in best:
            if h in out:continue
            f=fit(h)
            if f is None:continue
            b,a,rms=f
            if np.linalg.norm(pts[h[-1][0]][h[-1][1],:2]-pts[h[0][0]][h[0][1],:2])<3:continue
            miss=sorted(set(range(h[0][0],h[-1][0]+1))-{i for i,j in h})
            if len(miss)>max_missed:continue
            out[h]={"hits":list(h),"velocity_px_hour":b[1].tolist(),"acceleration_px_hour2":a.tolist(),"rms_px":rms,
                    "missing_frame_indices":miss,"median_peak":float(np.median([pts[i][j,2] for i,j in h]))}
    ordered=sorted(out.values(),key=lambda h:(-len(h["hits"]),h["rms_px"],-h["median_peak"]))
    # Preserve distinct alternatives; only suppress strict subsets of a longer hypothesis.
    kept=[]
    for h in ordered:
        if any(set(h["hits"])<=set(k["hits"]) for k in kept):continue
        kept.append(h)
        if len(kept)>=candidate_cap:break
    return {"state":"bounded_screening","tracks":kept,"seeds":len(seeds),"raw_pairs":raw_pairs,"eligible_seeds":total_seeds,
            "seed_cap_reached":total_seeds>len(seeds),"pruned_branches":pruned,
            "candidate_cap_reached":len(kept)>=candidate_cap,"search_complete":False}
