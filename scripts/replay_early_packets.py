"""Bounded public original-packet replay, not a representative sky sample."""
import argparse,csv,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from astroscout import ztf_original as z,survey_engine as se
from astroscout.ztf_witness import quality
from astroscout.early_evidence import diagnostic
from astroscout.candidate_review import digest
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    root=a.input;meta=json.loads((root/"manifest.json").read_text())
    for name in ("labels.json","observations.csv"):
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=meta["files"][name]:raise ValueError("trace changed")
    labels={x["oid"] for x in json.loads((root/"labels.json").read_text())}
    first={}
    for r in csv.DictReader((root/"observations.csv").open(encoding="utf-8")):
        if r["oid"] in labels and quality(r):
            oid=r["oid"]
            if oid not in first or float(r["mjd"])<float(first[oid]["mjd"]):first[oid]=r
    chosen=sorted(first.items(),key=lambda x:hashlib.sha256(x[0].encode()).hexdigest())[:8]
    def fetch(pair):
        oid,old=pair
        result={"oid":oid,"candid":old["candid"]}
        try:
            raw=se.request_json("GET",se.ALERCE+"objects/"+oid+"/detections")
            rows=se.records(raw,"detections")
            r=next(r for r in rows if str(r["candid"])==old["candid"])
            attempt,b=z.alerce_packet(oid,r);result["retrieval"]=attempt["state"]
            if b is None:return result
            f,_=z.parse_packet(b,oid,r);f["row_digest"]=digest(r)
            result.update(packet_sha256=f["packet_sha256"],limits=len(f["previous_limits"]),
                          diagnostic=diagnostic({"survey":"ztf","object_id":oid},{"rows":[r]},{"sync":{"state":"complete"},"image":{"response":[f]}}))
        except Exception as e:result["error"]=type(e).__name__
        return result
    with ThreadPoolExecutor(max_workers=3) as ex: records=list(ex.map(fetch,chosen))
    out={"selection":"first 8 hash-ranked labeled objects, earliest quality measurement in frozen observation window, not actual first alert","records":records,"scope":"public original packet controls; no negative labels, no precision estimate"}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8");print(json.dumps(out))
if __name__=="__main__":main()
