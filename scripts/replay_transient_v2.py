import argparse,json
from pathlib import Path
from astroscout.transient_search import rank_candidate
def main():
    p=argparse.ArgumentParser()
    p.add_argument("batch",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    a=json.loads((args.batch/"night_candidates.json").read_text(encoding="utf-8-sig"))
    ctx={}
    lookup=args.batch/"names_lookup.json"
    if lookup.exists():
        d=json.loads(lookup.read_text(encoding="utf-8-sig"))
        for x in d.get("results",[]):
            obj=x.get("object")
            if isinstance(obj,dict):
                ctx[str(x["key"]).split(":")[-1]]={**obj,"lookup_ok":True}
    ranked=[rank_candidate(c,ctx.get(str(c["oid"]))) for c in a]
    old={str(c["oid"]):i for i,c in enumerate(a,1)}
    ranked.sort(key=lambda x:(x["duplicate_state"]=="known_match",-x["priority"]))
    for i,c in enumerate(ranked,1):
        c["rank"]=i;c["old_rank"]=old[c["oid"]]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(ranked,indent=2),encoding="utf-8")
    print("candidates",len(ranked))
    for c in ranked[:15]:
        print(c["rank"],c["old_rank"],c["oid"],round(c["priority"],3),c["external_class"],c["duplicate_state"])
if __name__=="__main__":main()

