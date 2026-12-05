"""Exercise support families using the original astronomical gate and actual observation-bound fixture structure."""
import json,copy,sys
from pathlib import Path
from datetime import datetime,timezone
from astroscout import candidate_review as policy
from astroscout.scientific_assessment import assess
from scripts.benchmark_evidence_revision import fixture
from astroscout.support_families import task_supports,image_supports,support_families,restore_priority
def add_nights(row,snap,r,extra):
    rows=snap["rows"];base=rows[-1];img=r["image"]["response"][-1]
    oid=row["object_id"]
    for j in range(extra):
        x=dict(base,**{"r:diaSourceId":str(int(oid)+3+j),
              "r:visit":base["r:visit"]+(j+1)*100000,
              "r:midpointMjdTai":base["r:midpointMjdTai"]+j+1})
        rows.append(x)
        sid=x["r:diaSourceId"]
        r["image"]["response"].append(dict(img,source_id=sid,visit=str(x["r:visit"]),night=x["r:visit"]//100000,
            row_digest=policy.digest(x),triplet={k:{"source_id":sid,"oid":oid,"kind":k,"sha256":policy.digest([sid,k])} for k in ("Difference","Science","Template")}))
        # the minor-planet task is independent of the image-claim endpoint
    v=policy.source_version(rows,"Rubin")
    for x in r.values():x["version"]=v
    return v
def run():
    now=datetime.now(timezone.utc);out=[]
    for seed in range(32):
        row,snap,r,v=fixture(6000+seed,now)
        task=task_supports(row,snap,r,v,now)
        ref=assess(row,snap,r,v,now)["checks"]
        assert {k:c["state"] for k,c in task["claims"].items()}=={k:c["state"] for k,c in ref.items()}
        for extra in (1,2,3):
            s=copy.deepcopy(snap);z=copy.deepcopy(r);new=add_nights(row,s,z,extra)
            fam=image_supports(row,s,z,new,now)
            c=fam["claims"]["image"];n=2+extra
            assert len(c["minimal_supports"])==n*(n-1)//2
            assert c["single_removal_sensitive"]==[] and c["necessary_atoms"]==[]
            assert all(len(x)==2 for x in c["minimal_supports"])
            assert not c["nonmonotone"]
            # Corrupt one receipt: audit must not accept its unbound row digest.
            bad=copy.deepcopy(z);bad["image"]["response"][0]["row_digest"]="0"*64
            try:result=image_supports(row,s,bad,new,now)
            except ValueError:result={"claims":{}}
            assert "image" not in result["claims"]
            out.append({"seed":seed,"n":n,"minimal_supports":len(c["minimal_supports"]),"subsets":fam["subsets"],"corrupt_rejected":True})
    synthetic=support_families(("a","b","c"),lambda s:{"x":"yes"} if "a" in s or {"b","c"}<=set(s) else {})
    assert synthetic["claims"]["x"]["minimal_supports"]==[["a"],["b","c"]]
    # A nonmonotone state may match on a small and full set but fail on intermediate evidence.
    nonmono=support_families(("a","b"),lambda s:{"x":"yes"} if len(s)!=1 else {})
    assert nonmono["claims"]["x"]["nonmonotone"]
    p=restore_priority(synthetic["claims"],[],["a","b","c"],{"a":.5,"b":.5,"c":.5})
    assert abs(p["a"]-.375)<1e-10 and abs(p["b"]-.125)<1e-10
    return {"state":"complete","scope":"controlled astronomical gate fixtures and exact subset enumeration, not independent sky outcomes",
            "task_fixtures":32,"redundant_image_fixtures":len(out),"records":out,"nonmonotone_control":True,"repair_union_control":p}
if __name__=="__main__":
    p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True);r=run();p.write_text(json.dumps(r,indent=2));print("PASS",r["task_fixtures"],r["redundant_image_fixtures"],flush=True)
