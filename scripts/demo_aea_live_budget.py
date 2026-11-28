"""Standalone measured-cost provider demonstration on a known BTS source.

Fixed utilities are for integration testing only, not learned science scores.
"""
import argparse,json
from pathlib import Path
from astroscout.aea_live_budget import estimate_costs,run_budgeted
from astroscout.aea_providers import acquire

def main():
    p=argparse.ArgumentParser();p.add_argument("--profile",type=Path,required=True);p.add_argument("--objects",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("outputs/aea/phase3-live-budget"));p.add_argument("--seconds",type=float,default=15)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    profile=json.loads(a.profile.read_text())
    # The profile includes some replayed cache entries. These carry the
    # original cold-call duration; use only a unique original record per tool/object.
    records={}
    for r in profile["results"]:
        key=(r["object_id"],r["action"])
        records[key]={**r,"cache_hit":False}
    costs=estimate_costs(records.values())
    obj=next(r for r in json.loads(a.objects.read_text()) if r["year"]<=2022)
    tools={k:(lambda k=k:acquire(a.output/"cache",k,obj["oid"],obj["ra"],obj["dec"],obj["first_candid"])) for k in costs}
    u={"gaia":.7,"ps1":.6,"difference_stamp":.9}
    out=run_budgeted(tools,costs,lambda k,e:u[k],a.seconds)
    out["scope"]="known labeled source; illustrative fixed utilities, no trained classification or report"
    (a.output/"trace.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print("live budget",out["planned_seconds"],out["wall_seconds"],[(r["action"],r["status"],round(r["wall_seconds"],3)) for r in out["actions"]],flush=True)
if __name__=="__main__":main()
