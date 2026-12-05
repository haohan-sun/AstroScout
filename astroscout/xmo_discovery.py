"""Local XMO full-field discovery. No coordinates leave the machine."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import math
import numpy as np
from astropy.wcs import WCS
from astropy.io.fits import Header
from astropy.coordinates import SkyCoord
from astropy import units as u
from .xmo_followup import inventory,sha_file,covers
from .pipeline import prepare_pair,run_prepared
from .candidate_review import digest
from .review_agent import json_native

def _center(frame):
    w=WCS(Header.fromstring(frame["wcs"])).celestial
    h,b=frame["size"]
    return w.pixel_to_world((b-1)/2,(h-1)/2).icrs

def select_pairs(frames,max_pairs):
    """Match field geometry and instrument; distinct epochs, newest science first."""
    groups=defaultdict(list)
    for f in frames:
        if f["instrument"] and f["telescope"] and f["object"]:
            groups[tuple(f[k] for k in ("instrument","telescope","filter","object"))].append(f)
    options=[]
    for group in groups.values():
        ordered=sorted(group,key=lambda f:(f["mjd"],f["path"]))
        for sci in ordered[1:]:
            refs=[r for r in ordered if r["mjd"]<sci["mjd"]-.25]
            c=_center(sci)
            refs=[r for r in refs if covers(r,c.ra.deg,c.dec.deg)]
            if refs:options.append((sci,refs[0]))
    return sorted(options,key=lambda p:(-p[0]["mjd"],p[0]["path"]))[:max_pairs],len(options)

def _xyz(ra,dec):
    a,d=np.deg2rad([ra,dec])
    return np.array([np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)])

def associate(detections,radius=2.):
    """Complete-link spatial grouping, one measurement per science exposure."""
    from scipy.spatial import cKDTree
    rows=sorted(detections,key=lambda x:("zogy" not in x["methods"],-x["score"],x["science_sha256"],x["ra"],x["dec"]))
    if not rows:return []
    coords=np.stack([_xyz(d["ra"],d["dec"]) for d in rows])
    tree=cKDTree(coords);lim=2*math.sin(math.radians(radius/3600)/2)
    groups=[];membership={}
    for i,d in enumerate(rows):
        nearby=tree.query_ball_point(coords[i],lim)
        ns=set(nearby)
        eligible=[g for g in sorted({membership[j] for j in nearby if j in membership}) if all(j in ns for j in groups[g])]
        if len(eligible)==1:
            g=eligible[0]
            old=next((j for j in groups[g] if rows[j]["science_sha256"]==d["science_sha256"]),None)
            if old is None:
                groups[g].append(i);membership[i]=g
            else:
                rows[old]["methods"]=sorted(set(rows[old]["methods"]+d["methods"]))
                rows[old].setdefault("method_scores",{}).update(d.get("method_scores",{}))
                if d.get("artifact_score") is not None:rows[old]["artifact_score"]=d["artifact_score"]
                if d.get("model_sha256"):rows[old]["model_sha256"]=d["model_sha256"]
        else:
            if eligible:d["association_ambiguous"]=True
            membership[i]=len(groups);groups.append([i])
    groups=[[rows[j] for j in g] for g in groups]
    out=[]
    for g in groups:
        epochs={math.floor(d["mjd"]-.5) for d in g if d["epoch_verified"] and not d.get("image_quality_review")}
        best=g[0]
        key=digest({"source":"xmo","anchor":best["science_sha256"],"xy":[round(best["x"],3),round(best["y"],3)]})
        out.append({"id":"XMO-local-"+key[:24],"survey":"XMO","ra":best["ra"],"dec":best["dec"],
                    "verified_nights":len(epochs),"detections":g,
                    "state":"multi_night_review" if len(epochs)>=2 else "epoch_or_single_night_review",
                    "report_allowed":False,"coordinate_egress":False})
    return out

def search(root,max_frames=2000,max_pairs=8,threshold=5.,checkpoint=None,device="cpu"):
    if not Path(root).is_dir():raise ValueError("missing local FITS root")
    inv=inventory(root,max_frames)
    pairs,total=select_pairs(inv["frames"],max_pairs)
    receipts=[];detections=[]
    weights=sha_file(Path(checkpoint)) if checkpoint else None
    for sci,ref in pairs:
        rec={"science":sci["path"],"reference":ref["path"],"state":"unavailable"}
        try:
            hs,hr=sha_file(Path(sci["path"])),sha_file(Path(ref["path"]))
            if hs==hr:raise ValueError("duplicate exposure")
            pair=prepare_pair(Path(sci["path"]),Path(ref["path"]))
            result=run_prepared(pair,threshold=threshold)
            rows=[]
            def add(c,method,score):
                if c.ra is None or c.dec is None or not np.isfinite([c.ra,c.dec,c.x,c.y,score]).all():return
                rows.append({"x":float(c.x),"y":float(c.y),"ra":float(c.ra),"dec":float(c.dec),
                    "score":float(score),"methods":[method],"method_scores":{method:float(score)},"science_sha256":hs,"reference_sha256":hr,
                    "mjd":sci["mjd"],"epoch_verified":not(sci["time_conflict"] or ref["time_conflict"]),
                    "model_sha256":weights if method=="learned" else None,
                    "artifact_score":getattr(c,"artifact_score",None),"psf_chi2":getattr(c,"psf_chi2",None)})
            for c in result.candidates:add(c,"zogy",c.snr)
            model_count=0
            model_state="not_configured"
            if checkpoint:
                try:
                    from .learning import infer_full
                    model_input=run_prepared(pair,method="threshold")
                    predictions=infer_full(model_input,Path(checkpoint),device=device)
                    if sha_file(Path(checkpoint))!=weights:raise ValueError("checkpoint changed")
                    for c in predictions:add(c,"learned",c.score)
                    model_count=len(predictions);model_state="loaded"
                except Exception as exc:
                    model_state="failed:"+type(exc).__name__
            if sha_file(Path(sci["path"]))!=hs or sha_file(Path(ref["path"]))!=hr:raise ValueError("input changed")
            # High proposal density suggests poor subtraction, registration or bright-field residuals.
            # Retain every candidate but flag the pair for image-quality review.
            density=len(result.candidates)/max(1,int(result.metadata["searchable_pixels"]))*1e6
            rms=result.metadata.get("registration_rms_pixels")
            matched=result.metadata.get("registration_matched_stars")
            reg_ok=isinstance(rms,(int,float)) and rms<=.8 and isinstance(matched,int) and matched>=5
            quality_review=density>100 or not reg_ok or bool(result.metadata.get("candidates_truncated"))
            for row in rows:
                row["image_quality_review"]=quality_review
                row["filter_verified"]=bool(sci["filter"] and sci["filter"]==ref["filter"])
                row["registration_verified"]=bool(reg_ok)
            detections.extend(rows)
            rec.update(state="screened",science_sha256=hs,reference_sha256=hr,
                       epoch_conflict=bool(sci["time_conflict"] or ref["time_conflict"]),filter=sci["filter"],
                       zogy_count=len(result.candidates),model_count=model_count,model_state=model_state,
                       metadata=result.metadata,proposals_per_megapixel=density,image_quality_review=quality_review,registration_verified=bool(reg_ok),science_time_evidence=sci.get("time_evidence"),reference_time_evidence=ref.get("time_evidence"))
        except Exception as exc:rec.update(error=type(exc).__name__,detail=str(exc)[:180])
        receipts.append(rec)
    return json_native({"files_seen":inv["files_seen"],"inventory_errors":inv["errors"],
            "inventory_truncated":inv["truncated"],"eligible_pairs":total,"attempted_pairs":len(pairs),
            "pair_receipts":receipts,"candidates":associate(detections),"checkpoint_sha256":weights,
            "coverage_limited":bool(inv["truncated"] or total>len(pairs) or any(r["state"]!="screened" or str(r.get("model_state","")).startswith("failed") for r in receipts)),
            "report_allowed":False,"coordinate_egress":False})
