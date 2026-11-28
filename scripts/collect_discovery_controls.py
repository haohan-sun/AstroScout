"""Collect catalog-labeled nuclear-source control cohort; no classifier pseudo-labels."""
import argparse,csv,collections,concurrent.futures,hashlib,json,random
from pathlib import Path
from scripts.collect_aea_real import fetch
def main():
    a=argparse.ArgumentParser();a.add_argument("--catalog",type=Path,default=Path("datasets/discovery/nuclear_catalog_21628415.csv"));a.add_argument("--root",type=Path,default=Path("datasets/discovery/nuclear_alerts"));a=a.parse_args()
    raw=a.catalog.read_bytes()
    if hashlib.md5(raw).hexdigest()!="049de9fe22634449f09e3969943795a8":raise ValueError("catalog hash mismatch")
    a.root.mkdir(parents=True,exist_ok=True);(a.root/"raw").mkdir(exist_ok=True)
    groups=collections.defaultdict(list);seen=set()
    for r in csv.DictReader(raw.decode("utf8").splitlines()):
        oid=r["ZTF_ID"];year=int(oid[3:5])+2000
        if year not in (2020,2021,2022):continue
        if oid in seen:raise ValueError("duplicate catalog object")
        seen.add(oid);c=r["classification"];y=int(c!="AGN")
        groups[year,y].append({"oid":oid,"year":year,"label":y,"catalog_class":c,"tns":r["TNS_Name"],"ra":float(r["RA"]),"dec":float(r["DEC"]),"bibcode":r["Bibcode"]})
    rng=random.Random(20261129);sample=[]
    for (year,y),rs in sorted(groups.items()):
        rs=sorted(rs,key=lambda r:r["oid"]);rng.shuffle(rs);sample+=rs[:(100 if y==0 else 80)]
    sample.sort(key=lambda r:r["oid"])
    protocol={"catalog_doi":"10.5281/zenodo.21628415","catalog_md5":hashlib.md5(raw).hexdigest(),"seed":20261129,"selection":"2020-22 ZTF ID years, capped 100 catalog AGN / 80 confirmed SN,TDE per year, random within year/class; AGN control not event-level negative truth","splits":{"train":2020,"validation":2021,"test":2022},"counts":{str(k):v for k,v in collections.Counter((r["year"],r["label"]) for r in sample).items()},"labels":sample}
    f=a.root/"protocol.json"
    if f.exists() and json.loads(f.read_text())!=protocol:raise ValueError("changed protocol")
    f.write_text(json.dumps(protocol,indent=2));print("COHORT",protocol["counts"],flush=True)
    batches=[sample[i:i+16] for i in range(0,len(sample),16)]
    with concurrent.futures.ThreadPoolExecutor(4) as ex:r=list(ex.map(lambda b:fetch(a.root,b),batches))
    (a.root/"manifest.json").write_text(json.dumps(r,indent=2));print("COMPLETE",sum(x["status"]=="ok" for x in r),len(r),flush=True)
if __name__=="__main__":main()
