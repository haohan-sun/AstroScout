"""Generated private-archive publication with optimistic Git concurrency.

Never force-push or write public source repository; never overwrite human
ratings, existing evidence, or unrecognized candidate directories.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from . import review_agent as review
from .bot_runtime import Store,exclusive,dumps
from .candidate_review import digest

def git(root,*args):
    r=subprocess.run(["git","-C",str(root),*args],capture_output=True,text=True,timeout=120)
    if r.returncode:
        # Do not leak remote credentials or untrusted Git output.
        raise RuntimeError("git operation failed: "+args[0])
    return r.stdout.strip()

def github_repo(remote):
    m=re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?",remote)
    if not m:
        raise ValueError("explicit GitHub repository URL required")
    return m[1].lower()

def check_private(remote,*,get=None,env=None):
    env=os.environ if env is None else env
    key=env.get("ASTROSCOUT_ARCHIVE_TOKEN") or env.get("GH_TOKEN")
    if not key:
        raise ValueError("private repository verification requires a read token")
    if get is None:
        import requests
        get=requests.get
    repo=github_repo(remote)
    r=get("https://api.github.com/repos/"+repo,headers={"Authorization":"Bearer "+key,
        "Accept":"application/vnd.github+json"},timeout=(5,15),allow_redirects=False)
    r.raise_for_status()
    data=r.json()
    if data.get("private") is not True or str(data.get("full_name","")).lower()!=repo:
        raise ValueError("destination not verified private")

def prepare(root,store):
    base=root/"autonomous-agent"
    if base.is_symlink() or not base.resolve().is_relative_to(root.resolve()):
        raise ValueError("unsafe generated directory")
    base.mkdir(exist_ok=True)
    summary=store.summary()
    current={x["alias"]:x for x in summary["targets"]}
    registry=[]
    paths=[]
    for target in store.db.execute("SELECT * FROM targets ORDER BY alias"):
        r=json.loads(target["row_json"])
        alias=r["AS_alias"]
        latest=json.loads(target["latest_json"]) if target["latest_json"] else {}
        folder=root/r["folder"]
        if folder.is_symlink() or not folder.resolve().is_relative_to(root.resolve()):
            raise ValueError("unsafe candidate folder")
        if not folder.exists() and target["origin"]=="discovery":
            folder.mkdir()
            meta={**r,"registry_origin":"autonomous_agent","archive_status":"not submitted"}
            review.atomic(folder/"target.json",meta)
            paths.append(str((folder/"target.json").relative_to(root)))
            # Keep original evidence separate, with an attributable snapshot only.
            if latest.get("snapshot"):
                review.atomic(folder/"cloud-followup/latest.json",latest["snapshot"])
                paths.append(str((folder/"cloud-followup/latest.json").relative_to(root)))
        elif not folder.is_dir():
            raise ValueError("candidate folder missing")
        # New snapshots and decisions are written only to agent-owned files.
        if latest.get("snapshot") or latest.get("results"):
            payload={"alias":alias,"oid":r["object_id"],"version":latest.get("version"),
                     "snapshot":latest.get("snapshot",{}),"decision":current[alias]["decision"],
                     "review_in_progress":bool(latest.get("review_in_progress")),
                     "pending":current[alias]["pending"],"assessment":latest.get("assessment"),
                     "checks":latest.get("checks"),
                     "result_digests":{k:digest(v) for k,v in latest.get("results",{}).items()}}
            p=base/"targets"/(alias+".json")
            if p.parent.is_symlink() or not p.parent.resolve().is_relative_to(base.resolve()):
                raise ValueError("unsafe target export")
            review.atomic(p,payload)
            paths.append(str(p.relative_to(root)))
        registry.append({"alias":alias,"oid":r["object_id"],"survey":r["survey"],"folder":r["folder"],
                         "grade":current[alias]["grade"],"last_completed_grade":target["grade"],
                         "version":latest.get("version"),"origin":target["origin"]})
    # Preserve existing CSV fieldnames, order, and values. Append only newly
    # allocated survey IDs, with a verified unique alias/object/folder.
    csvpath=root/"targets.csv"
    if csvpath.is_symlink():
        raise ValueError("unsafe index")
    with csvpath.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; existing=list(reader)
    existing_alias={r["AS_alias"]:r["object_id"] for r in existing}
    existing_oid={r["object_id"]:r["AS_alias"] for r in existing}
    added=[]
    for x in registry:
        a,o=x["alias"],x["oid"]
        if a in existing_alias or o in existing_oid:
            if existing_alias.get(a)!=o or existing_oid.get(o)!=a:
                raise ValueError("index numbering conflict")
        elif x["origin"]=="discovery" and x["survey"].lower() in ("rubin","ztf"):
            added.append({"AS_alias":a,"object_id":o,"folder":x["folder"],"survey":x["survey"],
                          "status":"followup_unresolved","external_TNS":"","current_grade":""})
    if added:
        with csvpath.open("a",encoding="utf-8",newline="") as f:
            if csvpath.stat().st_size and not csvpath.read_bytes().endswith((b"\n",b"\r")):
                f.write("\n")
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            for r in added:
                w.writerow(r)
        paths.append("targets.csv")
    for name,data in (("registry.json",registry),("status.json",summary)):
        p=base/name
        review.atomic(p,data); paths.append(str(p.relative_to(root)))
    readme=base/"README.md"
    if readme.is_symlink():
        raise ValueError("unsafe generated README")
    lines=["# AstroScout autonomous review","",f"Updated UTC: {summary['as_of']}","",
           "Generated review priorities, not confirmed classifications.","",
           "| Alias | Survey | Grade | Pending checks |","|---|---|---|---|"]
    for x in summary["targets"]:
        lines.append(f"| {x['alias']} | {x['survey']} | {x['grade']} | {', '.join(x['pending'])} |")
    readme.write_text("\n".join(lines)+"\n",encoding="utf-8")
    paths.append(str(readme.relative_to(root)))
    return paths

def sync(store,archive,remote,branch="main",*,push=False):
    archive=archive.resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*",branch) or ".." in branch:
        raise ValueError("invalid branch")
    if github_repo(git(archive,"remote","get-url","origin"))!=github_repo(remote):
        raise ValueError("wrong archive origin")
    if git(archive,"status","--porcelain"):
        raise ValueError("archive checkout must be clean and dedicated")
    if git(archive,"branch","--show-current")!=branch:
        raise ValueError("wrong archive branch")
    if push:
        if store.allocation_checkpoint is None:
            raise ValueError("private publication requires a verified durable checkpoint lease")
        check_private(remote)
    git(archive,"fetch","origin",branch)
    head=git(archive,"rev-parse","HEAD")
    remote_head=git(archive,"rev-parse","FETCH_HEAD")
    if head!=remote_head:
        # Fast-forward only, and import new registry state before allocating IDs.
        git(archive,"merge","--ff-only",remote_head)
        if git(archive,"rev-parse","HEAD")!=remote_head:
            raise ValueError("archive checkout has unpublished local history")
    store.import_archive(archive)
    with tempfile.TemporaryDirectory(dir=store.root,prefix="archive-stage-") as tmp:
        work=Path(tmp)/"checkout"
        git(archive,"worktree","add","--detach",str(work),remote_head)
        try:
            paths=prepare(work,store)
            git(work,"add","--",*paths)
            if not git(work,"diff","--cached","--name-only"):
                return {"state":"unchanged"}
            if not push:
                return {"state":"prepared_only","files":len(paths)}
            git(work,"-c","user.name=AstroScout Bot","-c","user.email=astroscout-bot@users.noreply.github.com",
                "commit","-m","Update autonomous candidate registry and scientific review")
            commit=git(work,"rev-parse","HEAD")
            # Optimistic concurrency: normal push rejects a concurrent remote advance.
            git(work,"push","origin",f"HEAD:refs/heads/{branch}")
            git(archive,"fetch","origin",branch)
            git(archive,"merge","--ff-only","FETCH_HEAD")
            return {"state":"published","commit":commit,"files":len(paths)}
        finally:
            git(archive,"worktree","remove","--force",str(work))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",required=True,type=Path)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--remote",required=True)
    p.add_argument("--branch",default="main")
    p.add_argument("--push",action="store_true")
    p.add_argument("--checkpoint-dir",type=Path)
    a=p.parse_args(argv)
    if a.push and not a.checkpoint_dir:
        p.error("publication requires a verified checkpoint directory")
    import contextlib
    with contextlib.ExitStack() as stack:
        if a.checkpoint_dir:
            stack.enter_context(exclusive(a.checkpoint_dir/"writer.lock"))
        stack.enter_context(exclusive(a.state/"runtime.lock"))
        store=Store(a.state)
        try:
            advance=None
            if a.checkpoint_dir:
                from .checkpoints import bind
                advance=bind(store,a.checkpoint_dir,a.archive)
            result=sync(store,a.archive,a.remote,a.branch,push=a.push)
            if advance:advance()
            print(dumps(result))
        finally:
            store.close()
    return 0

if __name__=="__main__":
    raise SystemExit(main())
