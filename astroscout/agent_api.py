"""Provider-neutral AstroScout agent tools. Local execution, public objects only.

Tool arguments are data, not shell commands. No LLM client, secrets, reporting,
private archive access or unrestricted URLs are accepted by this API.
"""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import re
import sys

from . import integrated_runtime as runtime
from .survey_engine import identifier

VERSION="1.2"
def integer(lo,hi,default=None):
    r={"type":"integer","minimum":lo,"maximum":hi}
    if default is not None:r["default"]=default
    return r
def enum(values,default=None):
    r={"type":"string","enum":values}
    if default is not None:r["default"]=default
    return r
def tool(name,description,properties,required):
    return {"type":"function","function":{"name":name,"description":description,"parameters":
        {"type":"object","properties":properties,"required":required,"additionalProperties":False}}}

CYCLE=integer(0,2**53-1)
OBJECT={"survey":enum(["rubin","ztf"]),"oid":{"type":"string","maxLength":24}}
BOUNDS={"budget":integer(3,64,24),"http_limit":integer(1,100,40),"per_host":integer(1,30,12)}
TOOLS=[
    tool("discover","Run one bounded public alert discovery and autonomous scientific investigation cycle. Returns persisted receipts and coverage limits.",
         {"cycle":CYCLE,"hours":integer(1,168,48),"pages":integer(1,5,1),"limit":integer(1,100,25),"targets":integer(1,12,4),
          "extra_brokers":{"type":"boolean","default":True},**BOUNDS},["cycle"]),
    tool("inspect","Investigate one exact public Rubin or ZTF object in an isolated persistent workspace, using CASA and the scientific gate.",
         {"cycle":CYCLE,**OBJECT,**BOUNDS},["cycle","survey","oid"]),
    tool("list_candidates","List public candidate seeds in the discovery workspace, including source broker provenance; not a discovery catalogue.",
         {"limit":integer(1,100,25),"offset":integer(0,1000000,0),"survey":enum(["all","rubin","ztf"],"all")},[]),
    tool("get_investigation","Read stored claim state and task receipt summaries for a public object. No network calls.",
         {**OBJECT,"workspace":enum(["discovery","target"],"target")},["survey","oid"]),
    tool("get_cycle","Read an existing public alert or coronagraph cycle receipt; no new requests.",
         {"cycle":CYCLE,"workspace":enum(["discovery","coronagraph"],"discovery")},["cycle"]),
    tool("discover_coronagraph","Acquire recent public coronagraph FITS and run bounded local screening and scientific review. No automatic reports.",
         {"cycle":CYCLE,"fetch":{"type":"boolean","default":True},"http_limit":integer(1,100,40),"per_host":integer(1,30,12),"local_budget":integer(0,128,12),"local_targets":integer(1,32,4)},["cycle"]),
    tool("list_coronagraph","List public coronagraph candidate IDs, camera and current review-task states; no private XMO records.",
         {"limit":integer(1,100,25),"offset":integer(0,1000000,0),"camera":enum(["all","c2","c3","ccor1","ccor2"],"all"),"workspace":enum(["discovery","coronagraph"],"coronagraph")},[]),
    tool("get_coronagraph_review","Read public coronagraph candidate evidence summary, including measured and predicted support distinctions.",
         {"candidate_id":{"type":"string","maxLength":71},"workspace":enum(["discovery","coronagraph"],"coronagraph")},["candidate_id"]),
    tool("run_mission","Run public alert and coronagraph discovery in one persistent workspace with a shared logical and HTTP budget.",
         {"cycle":CYCLE,"mission_budget":integer(5,128,36),"hours":integer(1,168,48),"pages":integer(1,5,1),"limit":integer(1,100,25),
          "targets":integer(1,12,4),"local_targets":integer(1,32,4),"http_limit":integer(1,100,60),"per_host":integer(1,30,15),
          "fetch_corona":{"type":"boolean","default":True},"extra_brokers":{"type":"boolean","default":False}},["cycle"]),
    tool("capabilities","Read the API version, tool scope, model and reporting boundaries.",{},[]),
]
SCHEMAS={x["function"]["name"]:x["function"]["parameters"] for x in TOOLS}

def validate(name,args):
    if name not in SCHEMAS or not isinstance(args,dict):raise ValueError("unknown tool or invalid arguments")
    s=SCHEMAS[name];props=s["properties"]
    if set(args)-set(props) or set(s["required"])-set(args):raise ValueError("unknown or missing arguments")
    out={}
    for key,p in props.items():
        if key not in args:
            if "default" in p:out[key]=p["default"]
            continue
        v=args[key];t=p["type"]
        if t=="integer" and (type(v) is not int or not p["minimum"]<=v<=p["maximum"]):raise ValueError("invalid "+key)
        if t=="boolean" and type(v) is not bool:raise ValueError("invalid "+key)
        if t=="string" and (not isinstance(v,str) or len(v)>p.get("maxLength",128) or ("enum" in p and v not in p["enum"])):raise ValueError("invalid "+key)
        out[key]=v
    if "candidate_id" in out and not re.fullmatch(r"corona:[a-f0-9]{64}",out["candidate_id"]):raise ValueError("invalid candidate ID")
    if "oid" in out:out["oid"]=identifier(out["oid"],out["survey"])
    if "per_host" in out and out["per_host"]>out["http_limit"]:raise ValueError("per_host exceeds http_limit")
    return out

def tool_specs():
    # Fresh copy: callers cannot mutate validation rules.
    return json.loads(json.dumps(TOOLS))

class AgentAPI:
    def __init__(self,state):
        self.root=Path(state).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        marker=self.root/"ASTROSCOUT_AGENT_API_ONLY"
        if not marker.exists():
            if any(self.root.iterdir()):raise ValueError("use a new empty agent API state directory")
            marker.write_text("Public research API only. Never production state.",encoding="utf-8")
        elif marker.is_symlink() or not marker.is_file():raise ValueError("invalid state marker")
        self.discovery=self._path("discovery")
        self.corona=self._path("coronagraph")
    def _path(self,*parts):
        p=self.root.joinpath(*parts)
        if not p.resolve().is_relative_to(self.root) or any(q.is_symlink() for q in [p,*p.parents] if q!=self.root and q.is_relative_to(self.root)):raise ValueError("unsafe state path")
        return p
    def _target(self,survey,oid):
        key=hashlib.sha256((survey+":"+oid).encode()).hexdigest()
        return self._path("targets",key)
    def _db(self,workspace):
        p=workspace/"state.sqlite3"
        if not p.is_file() or p.is_symlink():return None
        c=sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)
        c.row_factory=sqlite3.Row
        return c
    def _list(self,survey="all",limit=25,offset=0):
        c=self._db(self.discovery)
        if c is None:return {"items":[],"total":0,"offset":offset,"limit":limit}
        with closing(c):
            condition="survey IN ('rubin','ztf')"
            params=[]
            if survey!="all":condition+=" AND survey=?";params.append(survey)
            total=c.execute("SELECT count(*) FROM integration_candidates WHERE "+condition,params).fetchone()[0]
            rows=c.execute("SELECT survey,payload,state,first_seen,last_seen FROM integration_candidates WHERE "+condition+" ORDER BY last_seen DESC,key LIMIT ? OFFSET ?",[*params,limit,offset])
            return {"total":total,"offset":offset,"limit":limit,"items":[{"survey":r["survey"],"oid":str(json.loads(r["payload"])["oid"]),
                     "providers":json.loads(r["payload"]).get("providers",[]),"state":r["state"],"first_seen":r["first_seen"],"last_seen":r["last_seen"]} for r in rows]}
    def _investigation(self,survey,oid,workspace):
        path=self.discovery if workspace=="discovery" else self._target(survey,oid)
        c=self._db(path)
        if c is None:return {"state":"not_investigated","survey":survey,"oid":oid}
        with closing(c):
            if not c.execute("SELECT 1 FROM sqlite_master WHERE name='unified_targets'").fetchone():
                return {"state":"not_investigated","survey":survey,"oid":oid}
            r=c.execute("SELECT alias,version,claim,last_service,sync_cycle,results FROM unified_targets WHERE survey=? AND oid=?",(survey,oid)).fetchone()
            if r is None:return {"state":"not_investigated","survey":survey,"oid":oid}
            claim=json.loads(r["claim"] or "{}")
            # Expose only scientific state, not arbitrary provider text, file paths
            # or credentials. Raw evidence remains in the local research workspace.
            results=json.loads(r["results"] or "{}")
            tasks=[]
            for t,v in results.items():
                if isinstance(v,dict):
                    tasks.append({"task":t,"state":v.get("state"),"version":v.get("version"),
                                  "receipt_sha256":hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()})
            requests=[dict(x) for x in c.execute("SELECT cycle,task,state,cost,version,digest,created,ended FROM unified_requests WHERE alias=? ORDER BY id DESC LIMIT 100",(r["alias"],))]
            allowed={k:claim[k] for k in ("terminal","findings","tokens","blocked","notes","state","grade","decision") if k in claim}
            return {"state":"investigated" if r["version"] else "pending_sync","survey":survey,"oid":oid,
                    "version":r["version"],"sync_cycle":r["sync_cycle"],"last_service":r["last_service"],"claim":allowed,
                    "tasks":tasks,"requests":requests,"workspace":workspace}
    def _corona(self,candidate_id=None,camera="all",limit=25,offset=0,workspace="coronagraph"):
        from .local_review import observations,review
        c=self._db(self.discovery if workspace=="discovery" else self.corona)
        if c is None:return {"state":"not_found"} if candidate_id else {"items":[],"total":0}
        with closing(c):
            where="survey IN ('c2','c3','ccor1','ccor2')";params=[]
            if candidate_id:where+=" AND key=?";params.append(candidate_id)
            if camera!="all":where+=" AND survey=?";params.append(camera)
            total=c.execute("SELECT count(*) FROM integration_candidates WHERE "+where,params).fetchone()[0]
            rows=c.execute("SELECT key,survey,payload,state FROM integration_candidates WHERE "+where+" ORDER BY first_seen,key LIMIT ? OFFSET ?",[*params,limit,offset]).fetchall()
            items=[]
            for r in rows:
                p=json.loads(r["payload"]);a,b,bad=observations(p)
                v=review(c,r["key"],p) if c.execute("SELECT 1 FROM sqlite_master WHERE name='local_review_tasks'").fetchone() else {"tasks":[]}
                # Task receipts contain counts, native evidence and motion metrics,
                # never user-supplied paths or private XMO coordinates.
                item={"candidate_id":r["key"],"camera":r["survey"],"state":r["state"],"measured_exposures":len(a),"predicted_exposures":b,"invalid_records":bad,
                      "review_tasks":[{"task":t["task"],"state":t["state"]} for t in v["tasks"]],"report_allowed":False}
                if candidate_id:
                    item["review"]=v
                    item["observations"]=[{k:o[k] for k in ("utc","sha256","solar_x_arcsec","solar_y_arcsec","x_fits_1based","y_fits_1based") if k in o} for o in a]
                    return item
                items.append(item)
            return {"state":"not_found"} if candidate_id else {"items":items,"total":total,"offset":offset,"limit":limit}
    def _corona_cycle(self,raw):
        result=self._cycle(raw)
        src=raw.get("stages",{}).get("coronagraph_acquisition",{})
        result["camera_coverage"]={k:{x:v[x] for x in ("state","day","frames","error") if x in v} for k,v in src.get("cameras",{}).items()}
        return result
    def _cycle(self,summary):
        stages=summary.get("stages",{})
        # Source receipts in these two stages come exclusively from public tools.
        # Return only structured counts/state, not arbitrary response bodies.
        d=stages.get("public_discovery",{})
        public={}
        for k,v in d.get("groups",{}).items():
            public[k]={"objects":v.get("objects"),"scope":v.get("scope"),"receipts":[
                {a:r[a] for a in ("provider","state","rows","objects","invalid","outside_window","selection_class","response_digest") if a in r}
                for r in v.get("receipts",[])]}
        dispatch=stages.get("scientific_dispatch",{})
        result={"cycle":summary["cycle"],"queue_counts":summary.get("queue_counts",{}),"http_attempts":summary.get("http_attempts"),
                "coverage":public,"dispatch":{k:dispatch[k] for k in ("state","error","budget","remaining","members","planning_modes","trained_surveys","aea_modes","aea_decisions","trace","interrupted") if k in dispatch},
                "local_review":{k:stages.get("local_scientific_review",{})[k] for k in ("state","budget","spent","remaining","scheduled_targets","tasks","outcomes") if k in stages.get("local_scientific_review",{})},
                "stage_status":{k:v.get("state","returned") for k,v in stages.items()},"outbox_count":summary.get("outbox_count")}
        if "mission_plan" in stages:
            result["mission_plan"]=stages["mission_plan"]
            result["mission_accounting"]=summary.get("mission_accounting")
            src=stages.get("coronagraph_acquisition",{})
            result["camera_coverage"]={k:{x:v[x] for x in ("state","day","frames","error") if x in v} for k,v in src.get("cameras",{}).items()}
        return result
    def call(self,name,arguments):
        a=validate(name,arguments)
        if name=="capabilities":
            result={"api_version":VERSION,"provider":"none","tool_names":list(SCHEMAS),"scope":"public research; bounded acquisition; no automatic reporting",
                    "aea":"native expected-value acquisition is default in rolling dispatch; historical BTS classifier remains separate",
                    "coronagraph":"public acquisition and native review tools; trained model admission separate","xmo":"local only; not exported by public API"}
        elif name=="discover":
            result=self._cycle(runtime.cycle_run(self.discovery,**a,public=True))
        elif name=="inspect":
            survey,oid=a.pop("survey"),a.pop("oid")
            key=hashlib.sha256((survey+":"+oid).encode()).hexdigest()
            seed=self._path("seeds",key+".json")
            runtime.review.atomic(seed,[{"survey":survey,"oid":oid}])
            result=self._cycle(runtime.cycle_run(self._target(survey,oid),**a,targets=1,public=False,seed_files=[seed]))
            result["investigation"]=self._investigation(survey,oid,"target")
        elif name=="run_mission":
            result=self._corona_cycle(runtime.cycle_run(self.discovery,**a,public=True))
        elif name=="discover_coronagraph":
            fetch=a.pop("fetch")
            raw=runtime.cycle_run(self.corona,**a,public=False,fetch_corona=fetch)
            result=self._corona_cycle(raw)
        elif name=="list_coronagraph":result=self._corona(**a)
        elif name=="get_coronagraph_review":result=self._corona(**a)
        elif name=="list_candidates":result=self._list(**a)
        elif name=="get_investigation":result=self._investigation(**a)
        elif name=="get_cycle":
            p=self._path(a["workspace"],"cycles",str(a["cycle"])+".json")
            read=self._corona_cycle if a["workspace"]=="coronagraph" else self._cycle
            result=read(json.loads(p.read_text(encoding="utf-8"))) if p.is_file() else {"state":"not_found","cycle":a["cycle"]}
        return {"api_version":VERSION,"tool":name,"research_only":True,"report_allowed":False,"result":result}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",type=Path)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("tools")
    c=sub.add_parser("call");c.add_argument("name");c.add_argument("arguments",nargs="?",default="-")
    a=p.parse_args(argv)
    if a.command=="tools":print(json.dumps(tool_specs(),ensure_ascii=False));return
    if a.state is None:p.error("--state is required for call")
    try:
        raw=sys.stdin.read(65537) if a.arguments=="-" else a.arguments
        if len(raw.encode())>65536:raise ValueError("arguments too large")
        result=AgentAPI(a.state).call(a.name,json.loads(raw))
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    except (ValueError,TypeError,KeyError,OSError,sqlite3.Error,RuntimeError) as exc:
        # No raw exception text (paths, secrets, provider text) in tool output.
        print(json.dumps({"api_version":VERSION,"tool":a.name,"error":type(exc).__name__,"report_allowed":False}))
        raise SystemExit(2)
if __name__=="__main__":main()
