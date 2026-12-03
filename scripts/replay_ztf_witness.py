"""Frozen historical ZTF photometry replay: positive support, not classifier recall."""
import argparse,csv,hashlib,json
from collections import defaultdict
from pathlib import Path
from datetime import datetime,timezone
from astroscout.ztf_witness import witness

def evaluate(root):
    root=Path(root)
    meta=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    for name in ("labels.json","observations.csv"):
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=meta["files"][name]:
            raise ValueError("frozen trace digest mismatch")
    labels={x["oid"]:x for x in json.loads((root/"labels.json").read_text(encoding="utf-8"))}
    groups=defaultdict(list)
    with (root/"observations.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):groups[row["oid"]].append(row)
    if set(labels)-set(groups):raise ValueError("label objects missing observations")
    out={k:{"objects":0,"rows":0,"two_quality_nights":0,"same_band_pair":0,
            "trend_supported":0,"conflicted":0,"no_rows_at_cutoff":0,"leave_one_night_out_robust":0}
         for k in ("known_sn_before_report","unlabeled_background_full_window","known_sn_full_window")}
    def add(key,rows):
        w=witness(rows)
        r=out[key];r["objects"]+=1;r["rows"]+=len(rows)
        r["two_quality_nights"]+=int(w["quality_nights"]>=2)
        r["same_band_pair"]+=int(w["pair_count"]>0)
        r["trend_supported"]+=int(w["trend_threshold_pass"])
        r["conflicted"]+=int(bool(w["conflicts"]))
        r["no_rows_at_cutoff"]+=int(not rows)
        r["leave_one_night_out_robust"]+=int(w["trend_threshold_pass"] and w["coverage_complete"] and
            len(w["leave_night_out"])==w["tested_nights"] and bool(w["leave_night_out"]) and all(x["survives"] for x in w["leave_night_out"]))
    for oid,rows in groups.items():
        if oid in labels:
            cutoff=datetime.fromisoformat(labels[oid]["report_utc"].replace("Z","+00:00")).timestamp()/86400+40587
            add("known_sn_before_report",[r for r in rows if float(r["mjd"])<cutoff])
            add("known_sn_full_window",rows)
        else:add("unlabeled_background_full_window",rows)
    return {"trace_sha256":meta["files"],"groups":out,"objects":len(groups),"rows":sum(map(len,groups.values())),
            "scope":"retrospective positive-enriched public trace; observation time, not alert availability; unlabeled background not negatives; witness support, not discovery recall"}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=evaluate(a.input)
    a.output.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
