"""Offline runtime inventory. Preserve all scientific evidence and receipts."""
import argparse,json,shutil
from pathlib import Path

def inventory(root):
    root=Path(root).resolve()
    if not root.is_dir():raise ValueError("runtime directory required")
    sizes={};counts={};symlinks=0
    for p in root.rglob("*"):
        if p.is_symlink():symlinks+=1;continue
        if not p.is_file():continue
        rel=p.relative_to(root);bucket=rel.parts[0] if len(rel.parts)>1 else "(root)"
        sizes[bucket]=sizes.get(bucket,0)+p.stat().st_size
        counts[bucket]=counts.get(bucket,0)+1
    return {"total_bytes":sum(sizes.values()),"free_bytes":shutil.disk_usage(root).free,
            "groups":{k:{"bytes":sizes[k],"files":counts[k]} for k in sorted(sizes)},
            "symlinks_skipped":symlinks,"deleted":0}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--state",required=True,type=Path)
    p.add_argument("--min-free-mib",type=int,default=1024);p.add_argument("--max-state-mib",type=int,default=10240)
    a=p.parse_args()
    if min(a.min_free_mib,a.max_state_mib)<1:p.error("positive storage limits required")
    r=inventory(a.state)
    r["within_limits"]=r["free_bytes"]>=a.min_free_mib*1048576 and r["total_bytes"]<=a.max_state_mib*1048576
    print(json.dumps(r,indent=2));return 0 if r["within_limits"] else 2
if __name__=="__main__":raise SystemExit(main())
