"""Retrospective, frozen archived snapshot replay with official TNS timestamps."""
import csv,io,zipfile,collections,hashlib,json,math,re
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
from scipy.spatial import cKDTree
from astroscout.snapshot_queue import key,eligible,review_queue
BASE=Path("outputs/live-survey")
OUT=Path("outputs/benchmark/snapshot-v6")
POLICIES=("evidence","brightness","recency","repeat","broker_sn")
START=datetime(2026,11,27,17,tzinfo=timezone.utc)
END=datetime(2026,11,28,15,tzinfo=timezone.utc)
def dt(s):return datetime.fromisoformat(s.replace("Z","+00:00")).replace(tzinfo=timezone.utc) if "+" not in s and not s.endswith("Z") else datetime.fromisoformat(s.replace("Z","+00:00")).astimezone(timezone.utc)
def mjd(t):return t.timestamp()/86400+40587
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def stamp(f):return datetime.fromtimestamp(f.stat().st_mtime,timezone.utc)
def xyz(ra,dec):
    a=np.deg2rad(ra);b=np.deg2rad(dec)
    return np.column_stack([np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)])
def tns():
    full=BASE/"archive-20261128T055611Z/tns_public_objects.csv.zip"
    fs=[full]+sorted(f for f in BASE.rglob("*.zip") if f!=full and "tns" in f.name.lower() and f.stat().st_size<1000000)
    rows={};coverage=set();sources=[]
    for f in fs:
        with zipfile.ZipFile(f) as z:
            with z.open(z.namelist()[0]) as fh:
                a=io.TextIOWrapper(fh,encoding="utf-8-sig");header=a.readline().strip()
                if f==full:
                    assert dt(header)==datetime(2026,11,28,tzinfo=timezone.utc)
                else:
                    # Use dated hourly intervals only; ignore misleading filenames.
                    m=re.fullmatch(r"(2026-11-28) (\d\d):00:00 - (\d\d):00:00",header)
                    if not m or int(m[3])-int(m[2])!=1 or int(m[3])>15:continue
                    coverage.add(int(m[2]))
                n=0
                for r in csv.DictReader(a):
                    try:
                        time=dt(r["time_received"]);ra=float(r["ra"]);dec=float(r["declination"])
                        if time>END or not (0<=ra<360 and -90<=dec<=90):continue
                    except (ValueError,KeyError):continue
                    name=r["name"];v={"name":name,"ra":ra,"dec":dec,"report":time.isoformat(),"internal":r["internal_names"],"group":r["reporting_group"],"type":r["type"]}
                    if name not in rows or time<dt(rows[name]["report"]):rows[name]=v
                    n+=1
                sources.append({"file":str(f.relative_to(BASE)),"sha256":sha(f),"header":header,"rows":n})
    if coverage!=set(range(15)):raise ValueError("incomplete hourly coverage "+str(sorted(coverage)))
    return list(rows.values()),sources
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # Distinct provider builds, freeze without looking at TNS labels.
    snaps=[];seen=set()
    for d in sorted(BASE.iterdir()):
        if not re.fullmatch(r"2026\d{4}T\d{6}Z",d.name):continue
        for s,file in (("ztf","ztf_bulk.json"),("lsst","rubin_bulk.json")):
            f=d/file
            if not f.exists():continue
            a=json.loads(f.read_text(encoding="utf8"));t=max(stamp(f),dt(a["generated_at"]))
            k=(s,a["generated_at"])
            if t<START or t>=END or k in seen:continue
            seen.add(k)
            assert a["source"]==s and a["window"]=="7d"
            snaps.append({"survey":s,"time":t,"build":a["generated_at"],"rows":a["rows"],"truncated":a["truncated"],"file":str(f.relative_to(BASE)),"sha256":sha(f)})
    snaps.sort(key=lambda a:(a["time"],a["survey"]))
    proto={"schema":"archived-snapshot-v6","start":START.isoformat(),"end":END.isoformat(),"budgets_per_survey_per_build":[10,25,50,100],"policies":POLICIES,"matching":"unique exact internal alias plus <=2 arcsec, or unique position <=1 arcsec; distinct official objects for hits","time":"max(provider build UTC, original archived file modification time); retrospective replay, not prospective detection","selection":"all distinct 7d new / tns=none provider builds saved before cutoff; ZTF truncated; no full stream claim","dedup":"one review per survey/object across snapshots per method; TNS outcome dedup by official name; known reports with receipt <= snapshot excluded retrospectively for all methods","outcome":"later public TNS report through cutoff; unlabeled objects not false positives; receipt not public availability or physical confirmation","snapshots":[{**{k:v for k,v in a.items() if k not in ("rows","time")},"time":a["time"].isoformat(),"rows":len(a["rows"])} for a in snaps]}
    f=OUT/"protocol.json";f.write_text(json.dumps(proto,indent=2))
    cat,sources=tns();print("TNS",len(cat),"snapshots",len(snaps),flush=True)
    coords=xyz([r["ra"] for r in cat],[r["dec"] for r in cat]);tree=cKDTree(coords);alias=collections.defaultdict(list)
    for i,r in enumerate(cat):
        for v in re.findall(r"ZTF\d{2}[a-z]+|\d{16,19}",r["internal"],re.I):alias[v.lower()].append(i)
    rad=lambda x:2*np.sin(np.deg2rad(x/3600)/2)
    def match(r):
        try:point=xyz([float(r["ra"])],[float(r["dec"])])[0]
        except (ValueError,TypeError,KeyError):return None
        if not np.isfinite(point).all():return None
        ix=tree.query_ball_point(point,rad(2))
        exact=[i for i in alias.get(str(r["object_id"]).lower(),[]) if i in ix]
        if len(exact)==1:i=exact[0];method="alias_position"
        elif len(exact)>1:return None
        else:
            near=[i for i in ix if np.linalg.norm(coords[i]-point)<=rad(1)]
            if len(near)!=1:return None
            i=near[0];method="unique_position"
        sep=2*np.arcsin(min(1,np.linalg.norm(coords[i]-point)/2))*180/np.pi*3600
        return {**cat[i],"sep_arcsec":float(sep),"method":method}
    universe=set();future=set();matches={};summary=[]
    for a in snaps:
        t=a["time"];rows=[];known=0;invalid=0;later=set()
        for r in a["rows"]:
            if not eligible(r,mjd(t)):invalid+=1;continue
            v=match(r);k=key(r)
            if v and dt(v["report"])<=t:known+=1;continue
            rows.append(r);universe.add(k)
            if v:
                matches[(a["file"],k)]=v;future.add(v["name"]);later.add(v["name"])
        a["eligible"]=rows
        summary.append({"survey":a["survey"],"time":t.isoformat(),"raw":len(a["rows"]),"eligible":len(rows),"prior_report_excluded":known,"other_excluded":invalid,"later_tns_matches":len(later),"truncated":a["truncated"]})
    results={}
    for b in proto["budgets_per_survey_per_build"]:
        results[str(b)]={}
        for policy in POLICIES:
            reviewed=set();hits={};count=0;per=[]
            for a in snaps:
                selected=review_queue(a["eligible"],mjd(a["time"]),b,reviewed,policy)
                count+=len(selected);now=a["time"];new=0
                for r in selected:
                    k=key(r);reviewed.add(k)
                    v=matches.get((a["file"],k))
                    if v and v["name"] not in hits:
                        hits[v["name"]]={**v,"object_id":k[1],"survey":k[0],"snapshot":now.isoformat(),"lead_hours":(dt(v["report"])-now).total_seconds()/3600};new+=1
                per.append({"survey":a["survey"],"time":now.isoformat(),"reviews":len(selected),"new_matches":new})
            leads=[v["lead_hours"] for v in hits.values()]
            results[str(b)][policy]={"reviews":count,"later_tns_hits":len(hits),"observed_match_fraction":len(hits)/count if count else None,"retrieval_of_later_matches":len(hits)/len(future) if future else None,"median_replay_lead_hours":float(np.median(leads)) if leads else None,"hits":list(hits.values()),"per_snapshot":per}
    # Actual prior watch archive timestamps, separate from new retrospective ranking.
    cases=[("171264332352454737","2026akxw","night-20261128T041343Z/night_candidates.json"),("171167616531955802","2026akxi","20261128T040850Z/cross_night_watch.json"),("ZTF26acisjmb","2026akvh","20261127T171541Z/alerce_frontier_screen.json")]
    cc=[]
    for oid,name,path in cases:
        ff=BASE/path;assert oid in ff.read_text(encoding="utf8")
        v=next(r for r in cat if r["name"]==name)
        # Exact alias may be missing in official entry; report distinction explicitly.
        t=stamp(ff);cc.append({"oid":oid,"tns":name,"file":path,"archive_sha256":sha(ff),"archive_time":t.isoformat(),"report":v["report"],"official_internal":v["internal"],"hours_before_report":(dt(v["report"])-t).total_seconds()/3600})
    out={"protocol_sha256":sha(f),"tns_sources":sources,"snapshot_summary":summary,"unique_eligible_survey_objects":len(universe),"unique_later_reports_in_eligible_snapshots":len(future),"results":results,"actual_archive_cases":cc}
    (OUT/"metrics.json").write_text(json.dumps(out,indent=2))
    print("UNIVERSE",len(universe),"later matches",len(future),"snapshots",summary,flush=True)
    for b,z in results.items():print("B",b,[(k,v["reviews"],v["later_tns_hits"],v["median_replay_lead_hours"]) for k,v in z.items()],flush=True)
    print("CASES",cc,flush=True)
if __name__=="__main__":main()
