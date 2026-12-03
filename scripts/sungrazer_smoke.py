"""Four-instrument ingestion/tracklet smoke test, not a discovery benchmark."""
import argparse,json
from collections import Counter
from pathlib import Path
from astroscout.sungrazer import search,INSTRUMENTS,url_for

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--date",required=True)
    a=p.parse_args()
    result={}
    for c in INSTRUMENTS:
        paths=sorted(x for x in (a.input/c).glob("*") if x.suffix.lower() in (".fits",".fts"))
        r=search(paths,c)
        (a.input/(c+"-tracks.json")).write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
        result[c]={"input_files":len(paths),"source_directory":url_for(c,a.date),
            "groups":[{"frames":len(g["frames"]),"tracklets":len(g["tracks"]),
                       "state_counts":dict(Counter(t["state"] for t in g["tracks"])),
                       "peak_counts":g["peak_counts"],"analysis_step":g["analysis_step"],
                       "exposures":g["frames"]} for g in r["groups"]],"rejected":r["rejected"]}
        print(c,[(g["frames"],g["tracklets"],g["state_counts"]) for g in result[c]["groups"]],flush=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
if __name__=="__main__":main()
