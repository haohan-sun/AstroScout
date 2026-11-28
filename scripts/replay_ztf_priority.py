"""Local shadow replay on public raw alert archives. Requires optional fastavro.
Never changes the live queue, candidate archives or reports.
"""
import argparse,collections,gzip,io,json,math
from pathlib import Path
import fastavro
import numpy as np
from astropy.io import fits
from astroscout.ztf_priority import BrightPriority,review_with_priority,known_sso,quality,jd,field
from astroscout.ztf_stamp import normalize_stamp,inspect_difference
def main():
    a=argparse.ArgumentParser();a.add_argument("--models",type=Path,default=Path("outputs/benchmark/ztf-priority-v4"));a.add_argument("--out",type=Path,required=True);a.add_argument("--archive",nargs="+",type=Path,default=[Path("outputs/live-survey"),Path("outputs/core-candidates")]);a=a.parse_args()
    models={h:BrightPriority.load(a.models/f"priority-day{h}.json") for h in (0,3)}
    files={}
    for p in a.archive:
        for f in p.rglob("*.avro"):files.setdefault(f.name,f)
    out=[];errors=[]
    for f in files.values():
        try:
            with f.open("rb") as h:alert=next(iter(fastavro.reader(h)))
            c=dict(alert["candidate"]);t=float(c["jd"]);oid=alert["objectId"]
            hist=[]
            for r in (alert.get("prv_candidates") or [])+[c]:
                if r.get("jd") is None or float(r["jd"])>t:continue
                r=dict(r)
                if r.get("magpsf") is None:r["upper_limit"]=True;r["d:tag"]="upperlim"
                hist.append(r)
            valid=[r for r in hist if quality(r) and float(r["fid"]) in (1,2)]
            trigger=min((jd(r) for r in valid),default=t)
            full=bool(valid and c.get("jdstarthist") is not None and trigger-float(c["jdstarthist"])<.05)
            h=3 if t-trigger>=3 else 0
            ctx={"alert_history_complete":full}
            v=review_with_priority([c],context=ctx,model=models[h],cutoff_jd=t,alert_history=hist)
            row={"oid":oid,"candid":str(c["candid"]),"known_sso":known_sso(c),"history_complete":full,"model_horizon":h,"review":v}
            try:
                im=[]
                for k in ("Science","Template","Difference"):
                    with fits.open(io.BytesIO(gzip.decompress(alert["cutout"+k]["stampData"])),memmap=False) as q:
                        im.append(np.array(q[0].data,copy=True))
                # Independent difference-stamp diagnostics; no promotion based on image alone.
                row["image"]=inspect_difference(im[2],float(c["fwhm"]))
                for x in im:normalize_stamp(x)
                row["normalization"]="ok"
            except Exception as e:row["image_error"]=str(e)
            out.append(row)
        except Exception as e:errors.append({"file":f.name,"error":repr(e)})
    sso=[r for r in out if r["known_sso"]]
    assert all(r["review"]["bright_peak_score"] is None for r in sso)
    # Preserve native V3 lanes; add a separate optional brightness-ranked review list.
    ranked=sorted([r for r in out if r["review"]["bright_peak_score"] is not None],key=lambda r:r["review"]["bright_peak_score"],reverse=True)
    report={"alerts":len(out),"errors":errors,"known_sso":len(sso),"known_sso_scored":sum(r["review"]["bright_peak_score"] is not None for r in sso),"score_states":dict(collections.Counter(r["review"]["bright_model_state"] for r in out)),"image_states":dict(collections.Counter(r.get("image",{}).get("status","unavailable") for r in out)),"normalization_failures":sum("image_error" in r for r in out),"rows":out,"bright_review_order":[{"oid":r["oid"],"candid":r["candid"],"score":r["review"]["bright_peak_score"]} for r in ranked],"scope":"selected archives, mostly known moving sources; image PSF is Gaussian proxy, not native PSF or verified class; score is conditional brightness priority, not discovery probability"}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k not in ("rows","bright_review_order")},flush=True)
if __name__=="__main__":main()
