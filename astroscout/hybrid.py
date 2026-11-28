"""Physics-guided ranking of transient proposals; validation-frozen operating points."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage, signal
from torch.utils.data import DataLoader
from .learning import (_load_predictor, _prepare_specs, _prepare, _features, load_manifest, InjectionPatches)
from .calibration import choose_threshold, summarize
from .reports import write_json

def physical_score(features, valid):
    """Inverse-variance Gaussian matched-filter statistic on science-minus-reference.
    Relative noise units cancel; this is not a full PSF-matched subtraction.
    """
    valid=np.asarray(valid,bool)
    noise=np.exp(np.asarray(features[3],dtype=np.float64))
    sigma=max(.45,float(np.median(features[4][valid]))*4/2.354820045) if valid.any() else 1.
    radius=int(np.ceil(4*sigma))
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    kernel=np.exp(-(x*x+y*y)/(2*sigma*sigma))
    kernel/=kernel.sum()
    inv=np.where(valid,1/noise**2,0.)
    d_over_v=np.where(valid,np.sinh(np.asarray(features[2],dtype=np.float64))/noise,0.)
    num=signal.fftconvolve(d_over_v,kernel,mode="same")
    den=signal.fftconvolve(inv,kernel**2,mode="same")
    coverage=signal.fftconvolve(valid.astype(float),kernel,mode="same")
    usable=valid & (coverage>=.95) & (den>1e-12)
    return np.divide(num,np.sqrt(np.maximum(den,0)),out=np.full(valid.shape,-np.inf),where=usable)

def fused_score(physical, logits):
    # Fixed bounded correction; learned evidence cannot dominate strong physical evidence.
    return physical+.75*np.clip(logits,-3,3)

def peaks(score, valid, border=4):
    masked=np.where(valid & np.isfinite(score),score,-np.inf)
    mask=np.isfinite(masked)&(masked==ndimage.maximum_filter(masked,size=5))
    if border:
        mask[:border]=mask[-border:]=False
        mask[:,:border]=mask[:,-border:]=False
    return np.nonzero(mask)

@torch.inference_mode()
def collect(model, patches, device):
    model.eval()
    rows={"physical":[],"hybrid":[]}
    for batch in DataLoader(patches,batch_size=16,shuffle=False):
        logits=model(batch["features"].to(device))[0].float().cpu().numpy()
        for feat,logit,valid,center,offset,snr in zip(batch["features"].numpy(),logits,batch["valid"].numpy(),batch["center"].numpy(),batch["offset"].numpy(),batch["snr"].numpy()):
            physical=physical_score(feat,valid)
            for name,score in (("physical",physical),("hybrid",fused_score(physical,logit))):
                yy,xx=peaks(score,valid)
                distance=np.full(len(xx),np.inf)
                if snr>0:
                    cy,cx=np.nonzero(center)
                    distance=np.hypot(xx-cx[0]-offset[0,cy[0],cx[0]],yy-cy[0]-offset[1,cy[0],cx[0]])
                rows[name].append((float(snr),score[yy,xx].astype(float),distance))
    return rows

def compare(manifest,checkpoint,output,samples=512,seed=7026):
    if output.exists(): raise FileExistsError(output)
    model,state,device=_load_predictor(checkpoint,"auto")
    specs=load_manifest(manifest)
    train=state["settings"]["training_pairs"]
    groups={r["group"] for r in train}
    files={Path(r[k]).resolve() for r in train for k in ("science","reference")}
    split={k:[s for s in specs if s.split==k] for k in ("val","test")}
    if any(not v for v in split.values()) or any(s.group in groups or s.science in files or s.reference in files for v in split.values() for s in v):
        raise ValueError("holdout missing or overlaps training")
    data={k:collect(model,InjectionPatches(_prepare_specs(v),samples,state["settings"]["patch_size"],seed+i),device) for i,(k,v) in enumerate(split.items())}
    rows={}
    for method in ("physical","hybrid"):
        v,t=data["val"][method],data["test"][method]
        rows[method]=[]
        for budget in (5.,10.,20.,50.):
            threshold=choose_threshold(v,budget)
            row={"validation_budget":budget,"validation":summarize(v,threshold),"test":summarize(t,threshold)}
            rows[method].append(row)
            print(method,budget,threshold,row["test"]["recall"],row["test"]["unmatched"],flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,{"checkpoint":str(checkpoint),"seed":seed,"samples_per_split":samples,"methods":rows,
        "protocol":"Physical matched statistic plus fixed bounded logit correction; validation-only thresholds; same deterministic injection patches; integer peak locations; unmatched not confirmed false positives."})

@torch.inference_mode()
def infer(result,checkpoint,threshold,*,method="hybrid",tile_size=256):
    """Full-grid tiled scoring with a shared halo. Returns sky-coordinate proposals."""
    if method not in ("physical","hybrid") or tile_size<32 or tile_size%2 or not np.isfinite(threshold):
        raise ValueError("invalid inference settings")
    model,state,device=_load_predictor(checkpoint,"auto")
    p=_prepare(result)
    h,w=p.science.shape
    halo=max(32,int(np.ceil(4*p.fwhm/2.354820045))+4)
    found=[]
    for y0 in range(0,h,tile_size):
        for x0 in range(0,w,tile_size):
            y1,x1=min(h,y0+tile_size),min(w,x0+tile_size)
            ty,tx=max(0,y0-halo),max(0,x0-halo)
            region=np.s_[ty:min(h,y1+halo),tx:min(w,x1+halo)]
            feat=_features(p,region)
            valid=p.valid[region]
            physical=physical_score(feat,valid)
            score=physical
            if method=="hybrid":
                logits=model(torch.from_numpy(feat).unsqueeze(0).to(device))[0][0].float().cpu().numpy()
                score=fused_score(physical,logits)
            yy,xx=peaks(score,valid,border=0)
            keep=(yy+ty>=y0)&(yy+ty<y1)&(xx+tx>=x0)&(xx+tx<x1)&(score[yy,xx]>=threshold)
            for iy,ix in zip(yy[keep],xx[keep]):
                y,x=int(iy+ty),int(ix+tx)
                if not (4<=x<w-4 and 4<=y<h-4): continue
                found.append({"x":x,"y":y,"score":float(score[iy,ix]),"physical_score":float(physical[iy,ix])})
    if found and result.wcs is not None and result.wcs.has_celestial:
        ra,dec=result.wcs.pixel_to_world_values([r["x"] for r in found],[r["y"] for r in found])
        for r,a,b in zip(found,ra,dec): r.update(ra=float(a),dec=float(b))
    return sorted(found,key=lambda r:r["score"],reverse=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--samples",type=int,default=512)
    a=p.parse_args();compare(a.manifest,a.checkpoint,a.output,a.samples)
if __name__=="__main__":main()
