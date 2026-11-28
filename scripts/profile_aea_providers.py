"""Measure independent evidence providers on one held-out BTS source per class."""
import argparse,concurrent.futures,json,statistics
from pathlib import Path
from astroscout.aea_providers import acquire
from scripts.collect_aea_real import CLASSES

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("datasets/aea/ztf_bts_pilot"));p.add_argument("--out",type=Path,default=Path("outputs/aea/phase2/providers"));a=p.parse_args()
    rows=json.loads((a.root/"objects.json").read_text())
    chosen=[next(r for r in rows if r["year"]==2024 and r["label"]==c) for c in CLASSES]
    actions=["gaia","ps1","difference_stamp"];jobs=[(r,k) for r in chosen for k in actions]
    def work(j):
        r,k=j;m=acquire(a.out/"cache",k,r["oid"],r["ra"],r["dec"],r["first_candid"]);print(r["oid"],k,m["status"],round(m["seconds"],2),m.get("bytes"),flush=True);return m
    with concurrent.futures.ThreadPoolExecutor(3) as ex:results=list(ex.map(work,jobs))
    stats={}
    for k in actions:
        z=[r for r in results if r["action"]==k];ok=[r for r in z if r["status"] in ("ok","no_match")]
        stats[k]={"attempts":len(z),"successful":len(ok),"failed":len(z)-len(ok),"no_match":sum(r["status"]=="no_match" for r in z),"median_seconds":statistics.median(r["seconds"] for r in z),"median_success_bytes":statistics.median(r["bytes"] for r in ok) if ok else None}
    (a.out/"profile.json").write_text(json.dumps({"scope":"five held-out labeled objects; independent network costs, not used in classification training or test features","results":results,"summary":stats},indent=2));print("PROFILE",stats,flush=True)
if __name__=="__main__":main()
