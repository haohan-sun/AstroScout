"""Re-fetch disjoint frozen extension listed in protocol.json."""
import argparse,hashlib,json,concurrent.futures
from pathlib import Path
from scripts.collect_aea_real import fetch
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("datasets/discovery/nuclear_extension"));a=p.parse_args()
    proto=json.loads((a.root/"protocol.json").read_text());sample=proto["labels"]
    assert len({r["oid"] for r in sample})==len(sample)
    (a.root/"raw").mkdir(exist_ok=True)
    batches=[sample[i:i+16] for i in range(0,len(sample),16)]
    with concurrent.futures.ThreadPoolExecutor(4) as ex:r=list(ex.map(lambda b:fetch(a.root,b),batches))
    (a.root/"manifest.json").write_text(json.dumps(r,indent=2));print("COMPLETE",sum(x["status"]=="ok" for x in r),len(r),flush=True)
if __name__=="__main__":main()
