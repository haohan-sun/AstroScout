"""Reproduce an image-only search, then evaluate a previously known target.

The input directory must contain the original FITS. Labels are opened only
after the blind output is written. This is not an untouched evaluation set.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from astroscout.sungrazer import search

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--blind-output",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--beam-search",action="store_true")
    a=p.parse_args()
    if a.blind_output.resolve()==a.output.resolve() or a.blind_output.exists() or a.output.exists():
        p.error("choose distinct new output paths")
    paths=sorted(x for x in a.fits.iterdir() if x.suffix.lower() in (".fts",".fits"))
    start=time.monotonic()
    result=search(paths,"c2",beam_search=a.beam_search)
    raw=json.dumps(result,indent=2,allow_nan=False).encode("utf-8")
    with a.blind_output.open("xb") as f:f.write(raw)
    labels={x["fits"]:(x["x0_native"],x["y0_native"]) for x in json.loads(a.labels.read_text(encoding="utf-8"))}
    rows=[]
    passes=("core","c2_edge_weak","c2_edge_gap","multi_hypothesis") if a.beam_search else ("core","c2_edge_weak","c2_edge_gap")
    for g in result["groups"]:
        for h in g["tracks"]:
            d={o["frame"]:float(np.linalg.norm(np.asarray([o["x_fits_1based"]-1,o["y_fits_1based"]-1])-labels[o["frame"]]))
                for o in h["observations"] if o["frame"] in labels}
            rows.append({"pass":h["search_pass"],"matches":sum(v<=4 for v in d.values()),"distances_px":d,"track":h})
    summary={"input_files":len(paths),"labels":len(labels),"blind_sha256":hashlib.sha256(raw).hexdigest(),
             "groups":[{k:v for k,v in g.items() if k!="tracks"} for g in result["groups"]],
             "proposal_counts":{p:sum(r["pass"]==p for r in rows) for p in passes},
             "best_matches":{p:max((r["matches"] for r in rows if r["pass"]==p),default=0) for p in passes},
             "matched":[r for r in rows if r["matches"]>=5],"seconds":time.monotonic()-start,
             "scope":"Previously observed Meyer development case; labels used after detection; no independent sensitivity or false positive estimate"}
    with a.output.open("x",encoding="utf-8") as f:json.dump(summary,f,indent=2,allow_nan=False)
    print(summary["proposal_counts"],summary["best_matches"],flush=True)
if __name__=="__main__":main()
