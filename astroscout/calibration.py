"""Validation-only detection operating points; held-out injection comparisons."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader
from .learning import InjectionPatches, _load_predictor, _prepare_specs, load_manifest
from .reports import write_json

@torch.inference_mode()
def collect_peaks(model, patches, device, batch_size=16):
    model.eval()
    rows=[]
    for batch in DataLoader(patches,batch_size=batch_size,shuffle=False):
        logits, offsets, *_=model(batch["features"].to(device))
        scores=logits.sigmoid().cpu().numpy()
        offsets=offsets.cpu().numpy()
        for score, off, valid, center, target_offset, snr in zip(scores,offsets,batch["valid"].numpy(),batch["center"].numpy(),batch["offset"].numpy(),batch["snr"].numpy()):
            masked=np.where(valid,score,-np.inf)
            peaks=valid & (masked==ndimage.maximum_filter(masked,size=5)) & (score>0)
            peaks[:4]=peaks[-4:]=False
            peaks[:,:4]=peaks[:,-4:]=False
            yy,xx=np.nonzero(peaks)
            distance=np.full(len(xx),np.inf)
            if snr>0:
                cy,cx=np.nonzero(center)
                assert len(cx)==1
                distance=np.hypot(xx+off[0,yy,xx]-cx[0]-target_offset[0,cy[0],cx[0]],yy+off[1,yy,xx]-cy[0]-target_offset[1,cy[0],cx[0]])
            rows.append((float(snr),score[yy,xx].astype(float),distance))
    return rows

def summarize(rows, threshold):
    bins={k:[0,0] for k in ("3-5","5-10","10-20","20-32")}
    detected=matched=injected=0
    distances=[]
    for snr,scores,distance in rows:
        keep=scores>=threshold
        detected+=int(keep.sum())
        if snr<=0: continue
        injected+=1
        key=tuple(bins)[int(np.searchsorted([5,10,20],snr,side="right"))]
        bins[key][1]+=1
        nearest=float(np.min(distance[keep],initial=np.inf))
        if nearest<=2:
            matched+=1; bins[key][0]+=1; distances.append(nearest)
    return {"threshold":float(threshold),"patches":len(rows),"injected":injected,"matched":matched,"detections":detected,
            "unmatched":detected-matched,"unmatched_per_100_patches":100*(detected-matched)/len(rows),
            "recall":matched/injected if injected else None,"matched_fraction":matched/detected if detected else None,
            "snr_bins":bins,"median_position_error_px":float(np.median(distances)) if distances else None}

def choose_threshold(rows,budget):
    """Lowest threshold satisfying the validation unmatched budget; ties stay intact."""
    # Each patch contributes one matched detection at most. A highest-scoring
    # in-radius peak is the true positive; all other peaks are unmatched.
    negatives=[]
    for snr,scores,distance in rows:
        keep=np.ones(len(scores),bool)
        true=np.flatnonzero(distance<=2) if snr>0 else np.array([],dtype=int)
        if len(true): keep[true[np.argmax(scores[true])]]=False
        negatives.extend(scores[keep])
    max_unmatched=int(np.floor(budget*len(rows)/100))
    if len(negatives)<=max_unmatched:
        return min((float(np.min(scores)) for _,scores,_ in rows if len(scores)),default=0.)
    ranked=np.sort(np.asarray(negatives))[::-1]
    return float(np.nextafter(ranked[max_unmatched],np.inf))

def run(manifest,checkpoints,output,samples=512,budgets=(5.,10.,20.,50.),seed=7026,device="auto"):
    if output.exists(): raise FileExistsError(output)
    if samples<1 or any(not np.isfinite(b) or b<0 for b in budgets): raise ValueError("invalid samples or budget")
    specs=load_manifest(manifest)
    val=[s for s in specs if s.split=="val"]; test=[s for s in specs if s.split=="test"]
    if not val or not test: raise ValueError("validation and test groups required")
    results=[]
    # All models share exact patch instances and seeds, including background perturbations.
    cached={}
    for checkpoint in checkpoints:
        model,state,target=_load_predictor(checkpoint,device)
        settings=state.get("settings",{})
        train=settings.get("training_pairs",[])
        if not train: raise ValueError("checkpoint lacks training provenance")
        groups={r["group"] for r in train}
        files={Path(r[k]).resolve() for r in train for k in ("science","reference")}
        if any(s.group in groups or s.science in files or s.reference in files for s in val+test):
            raise ValueError("holdout overlaps training")
        size=settings.get("patch_size",64)
        if cached and size not in cached: raise ValueError("comparison requires identical patch sizes")
        if size not in cached:
            cached[size]=(InjectionPatches(_prepare_specs(val),samples,size,seed),InjectionPatches(_prepare_specs(test),samples,size,seed+1))
        v,t=cached[size]
        vr=collect_peaks(model,v,target)
        thresholds=[(float(b),choose_threshold(vr,b)) for b in budgets]
        tr=collect_peaks(model,t,target)
        row={"checkpoint":str(checkpoint),"sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
             "architecture":state["architecture"],"epoch":state.get("epoch"),"default_test":summarize(tr,0.5),
             "operating_points":[{"validation_budget":b,"validation":summarize(vr,q),"test":summarize(tr,q)} for b,q in thresholds]}
        results.append(row)
        print(checkpoint,[(o["validation_budget"],round(o["test"]["recall"],3),o["test"]["unmatched"]) for o in row["operating_points"]],flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,{"protocol":"Validation unmatched peaks per 100 patches; frozen thresholds on test; unlabeled real background, not true false positive rate.",
      "seed":seed,"samples_per_split":samples,"val_groups":[s.group for s in val],"test_groups":[s.group for s in test],"models":results})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True); p.add_argument("--checkpoint",type=Path,action="append",required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--samples",type=int,default=512)
    p.add_argument("--seed",type=int,default=7026); p.add_argument("--device",default="auto")
    a=p.parse_args(); run(a.manifest,a.checkpoint,a.output,a.samples,seed=a.seed,device=a.device)
if __name__=="__main__": main()
