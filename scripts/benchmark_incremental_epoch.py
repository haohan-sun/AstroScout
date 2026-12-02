"""Replay public Rubin observation prefixes with a simulated ephemeris transport.

This measures the request count for exact query reuse, not SkyBoT accuracy
or real provider latency. No coordinates or object IDs are written to output.
"""
import argparse,json,tempfile
from datetime import datetime,timezone,timedelta
from pathlib import Path
from astropy.time import Time
from astroscout.epoch_cache import EpochCache
from astroscout.transient_search import valid

def replay(root):
    clock=[datetime(2026,12,3,tzinfo=timezone.utc)]
    calls=[0]
    def provider(ra,dec,jd,obs,radius):
        calls[0]+=1
        return {"state":"no_match","results":[],"epoch_jd":jd,"observer":obs,
                "radius_arcsec":radius,"checked_utc":clock[0].isoformat(),"sha256":"a"*64}
    baseline=hits=targets=unique=0
    with tempfile.TemporaryDirectory() as d:
        for i,p in enumerate(sorted(Path(root).glob("targets/rubin/*/sources.json"))):
            rows=json.loads(p.read_text(encoding="utf-8"))
            queries=sorted({(float(r["r:midpointMjdTai"]),float(r["r:ra"]),float(r["r:dec"])) for r in rows if valid(r)})
            if not queries:continue
            targets+=1
            unique+=len(queries)
            n=len(queries)
            cache=EpochCache(Path(d)/str(i),provider,lambda:clock[0])
            start=datetime(2026,12,3,tzinfo=timezone.utc)
            for step,fraction in enumerate((.25,.5,.75,1.)):
                clock[0]=start+timedelta(hours=step)
                prefix=queries[:max(1,int(n*fraction+.999999))]
                for mjd,ra,dec in prefix:
                    jd=float(Time(mjd,format="mjd",scale="tai").utc.jd)
                    out=cache.query(ra,dec,jd,"X05")
                    hits+=out["cache_reused"]
                    baseline+=1
    return {"protocol":"four growing observation prefixes, simulated transport, one hour between prefixes",
            "targets":targets,"unique_exact_epoch_queries":unique,"baseline_requests":baseline,
            "incremental_requests":calls[0],"cache_hits":hits,
            "request_reduction_fraction":hits/baseline if baseline else None,
            "scope":"real public Rubin observation times and positions; simulated provider results; not real-sky accuracy or measured network speed"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=replay(a.input)
    if not result["targets"]:p.error("no eligible public Rubin source files")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))
if __name__=="__main__":main()
