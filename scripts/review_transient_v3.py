"""Review arbitrary Rubin or ZTF JSON batches without private candidate fixtures."""
import argparse,json
from pathlib import Path
from astroscout.transient_review import review_rubin,review_ztf,sort_key

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="JSON array with oid, survey, rows or detections, optional history and context")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=[]
    for item in json.loads(a.input.read_text(encoding="utf-8-sig")):
        survey=item["survey"].lower()
        if survey=="rubin":
            review=review_rubin(item["rows"],item.get("context"))
        elif survey=="ztf":
            review=review_ztf(item["detections"],item.get("history"),item.get("context"))
        else:
            raise ValueError("unknown survey: "+survey)
        result.append({"oid":str(item["oid"]),"survey":survey,**review})
    result.sort(key=sort_key)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("reviewed",len(result))
if __name__=="__main__":main()
