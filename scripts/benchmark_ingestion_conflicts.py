"""Paired public-observation replay of injected duplicate identity faults."""
import argparse,json,copy
from pathlib import Path
from astroscout.survey_engine import unique_rows,ObservationConflict,valid
from astroscout.candidate_review import digest

def replay(root):
    result={"targets":0,"source_rows":0,"clean_admitted":0,"repeat_admitted":0,"conflicting_duplicate_rejected":0,
            "fault_cases":0,"pre_audit_silent_dedup_fault_cases":0}
    for p in sorted(Path(root).glob("targets/rubin/*/sources.json")):
        rows=json.loads(p.read_text(encoding="utf-8"))
        if not rows:continue
        oid=str(rows[0]["r:diaObjectId"])
        if not any(valid(x) for x in rows):continue
        result["targets"]+=1;result["source_rows"]+=len(rows)
        try:base=unique_rows(rows,"rubin",oid)
        except ObservationConflict:continue
        result["clean_admitted"]+=1
        row=next(x for x in base if valid(x))
        exact=copy.deepcopy(row)
        if digest(unique_rows(rows+[exact],"rubin",oid))==digest(base):
            result["repeat_admitted"]+=1
        for field,value in (("r:psfFlux",row["r:psfFlux"]*2),
                            ("r:midpointMjdTai",row["r:midpointMjdTai"]+.01),
                            ("r:visit",int(row["r:visit"])+1),
                            ("r:ra",(row["r:ra"]+.01)%360)):
            bad=dict(row,**{field:value})
            result["fault_cases"]+=1
            # Prior deduplication accepted one row per exact source ID,
            # choosing the quality-preferred record without checking conflict.
            result["pre_audit_silent_dedup_fault_cases"]+=1
            try:unique_rows(rows+[bad],"rubin",oid)
            except ObservationConflict:result["conflicting_duplicate_rejected"]+=1
    result["scope"]="real public Rubin rows with injected faults; not real-world corruption prevalence or astrophysical accuracy"
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=replay(a.input)
    if not result["targets"]:p.error("no eligible public sample")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))
if __name__=="__main__":main()
