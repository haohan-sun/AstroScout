"""Immutable generation checkpoints for a verified private durable filesystem.

The caller must hold the shared filesystem writer lock for the whole cycle.
No claim that an ephemeral cloud directory or ordinary Library upload is a
shared durable filesystem. The caller must independently verify that property.
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime,timezone
from .review_agent import atomic
from .candidate_review import digest

SCHEMA="astroscout-checkpoint-v1"
HEX=set("0123456789abcdef")

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def fsync_file(p):
    with Path(p).open("r+b") as f:
        os.fsync(f.fileno())

def fsync_dir(p):
    # Directory fsync is available on POSIX. Windows uses atomic rename;
    # the operator must validate crash durability of the actual filesystem.
    if os.name=="posix":
        fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

def hash_valid(s):
    return isinstance(s,str) and len(s)==64 and set(s)<=HEX

def read_pointer(root):
    p=Path(root)/"CURRENT.json"
    if not p.is_file() or p.is_symlink():raise ValueError("trusted checkpoint missing")
    m=json.loads(p.read_text(encoding="utf-8"))
    if m.get("schema")!=SCHEMA or type(m.get("generation"))!=int or m["generation"]<1:
        raise ValueError("invalid checkpoint pointer")
    if not hash_valid(m.get("manifest_sha256")):raise ValueError("invalid checkpoint hash")
    return m

def file_path(root,relative):
    p=Path(root)/relative
    if not isinstance(relative,str) or Path(relative).is_absolute() or not p.resolve().is_relative_to(Path(root).resolve()) or p.is_symlink():
        raise ValueError("unsafe checkpoint path")
    return p

def verify_db(path):
    con=sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)
    try:
        if con.execute("PRAGMA integrity_check").fetchone()[0]!="ok":raise ValueError("corrupt checkpoint database")
        generation=json.loads(con.execute("SELECT value FROM meta WHERE key='checkpoint_generation'").fetchone()[0])
        mapping=sorted((str(a),str(o)) for a,o in con.execute("SELECT alias,oid FROM targets"))
        return generation,digest(mapping)
    finally:con.close()

def verify(root):
    root=Path(root).resolve()
    ptr=read_pointer(root)
    folder=root/"generations"/str(ptr["generation"])
    mf=folder/"manifest.json"
    if not mf.is_file() or sha(mf)!=ptr["manifest_sha256"]:raise ValueError("checkpoint manifest mismatch")
    m=json.loads(mf.read_text(encoding="utf-8"))
    if m.get("schema")!=SCHEMA or m.get("generation")!=ptr["generation"]:raise ValueError("checkpoint generation mismatch")
    db=folder/"state.sqlite3"
    if sha(db)!=m["database_sha256"]:raise ValueError("checkpoint database hash mismatch")
    if verify_db(db)!=(m["generation"],m["registry_sha256"]):raise ValueError("checkpoint database metadata mismatch")
    for rel,h in m["files"].items():
        file_path(root,rel)
        if not hash_valid(h):raise ValueError("invalid evidence digest")
        blob=root/"blobs"/h
        if not blob.is_file() or blob.is_symlink() or sha(blob)!=h:raise ValueError("missing or corrupt checkpoint evidence")
    return m,db

def restore(root,state):
    state=Path(state).resolve();state.mkdir(parents=True,exist_ok=True)
    db=state/"state.sqlite3"
    if db.exists() or (state/"state.sqlite3-wal").exists() or (state/"state.sqlite3-shm").exists():
        raise ValueError("restore requires a fresh state workspace")
    m,source=verify(root)
    for rel,h in m["files"].items():
        dest=file_path(state,rel)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(Path(root)/"blobs"/h,dest)
    tmp=state/"restore.tmp";shutil.copyfile(source,tmp);os.replace(tmp,db)
    return m

def evidence_files(state):
    # Journal and raw provider responses are in SQLite; cached image bytes and
    # diagnostics in these directories. Original external XMO FITS are separate.
    for name in ("fits","xmo","models"):
        base=state/name
        if base.is_symlink():raise ValueError("unsafe evidence directory")
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if p.is_symlink():raise ValueError("unsafe evidence link")
                if p.is_file() and p.suffix.lower() in (".fits",".fts",".fz",".avro",".json",".gz",".zip"):
                    if not p.resolve().is_relative_to(state):raise ValueError("unsafe evidence path")
                    yield p

def commit(store,root,expected):
    root=Path(root).resolve()
    current=read_pointer(root)["generation"] if (root/"CURRENT.json").exists() else 0
    if current!=expected or store.getmeta("checkpoint_generation",0)!=expected:
        raise ValueError("stale checkpoint generation")
    generation=expected+1
    generations=root/"generations";generations.mkdir(parents=True,exist_ok=True)
    blobs=root/"blobs";blobs.mkdir(exist_ok=True)
    folder=generations/str(generation)
    if folder.exists():raise ValueError("unpublished generation requires reconciliation")
    with store.db:
        store.setmeta("checkpoint_generation",generation)
    try:
        with tempfile.TemporaryDirectory(dir=generations,prefix="stage-") as t:
            tmp=Path(t);db=tmp/"state.sqlite3"
            con=sqlite3.connect(db)
            try:store.db.backup(con)
            finally:con.close()
            gen,registry=verify_db(db)
            if gen!=generation:raise ValueError("checkpoint database generation mismatch")
            files={}
            for p in evidence_files(store.root):
                h=sha(p);dest=blobs/h
                if dest.exists():
                    if dest.is_symlink() or sha(dest)!=h:raise ValueError("corrupt existing evidence blob")
                else:
                    with tempfile.NamedTemporaryFile(dir=blobs,delete=False) as f:temp=Path(f.name)
                    try:
                        shutil.copyfile(p,temp)
                        if sha(temp)!=h:raise ValueError("source evidence changed during checkpoint")
                        fsync_file(temp)
                        os.replace(temp,dest)
                        fsync_dir(blobs)
                    finally:temp.unlink(missing_ok=True)
                files[p.relative_to(store.root).as_posix()]=h
            m={"schema":SCHEMA,"generation":generation,"database_sha256":sha(db),
               "registry_sha256":registry,"files":files,"created_utc":datetime.now(timezone.utc).isoformat()}
            atomic(tmp/"manifest.json",m)
            fsync_file(db);fsync_file(tmp/"manifest.json");fsync_dir(tmp)
            # Directory rename preserves immutable generations; pointer is the sole commit marker.
            os.rename(tmp,folder)
            fsync_dir(generations)
        if (read_pointer(root)["generation"] if (root/"CURRENT.json").exists() else 0)!=expected:
            raise ValueError("checkpoint generation changed during commit")
        atomic(root/"CURRENT.json",{"schema":SCHEMA,"generation":generation,
              "manifest_sha256":sha(folder/"manifest.json")})
        fsync_file(root/"CURRENT.json");fsync_dir(root)
        return generation
    except BaseException:
        # Never continue allocation after an uncertain commit.
        store.allocation_checkpoint=None
        raise

def canonical_archive(archive,expected_head):
    from .archive_sync import check_private
    def git(*args):
        return subprocess.check_output(["git","-C",str(archive),*args],text=True).strip()
    if expected_head is None:
        expected_head=git("rev-parse","HEAD")
    if not isinstance(expected_head,str) or len(expected_head)!=40 or set(expected_head)-HEX:
        raise ValueError("explicit canonical archive commit required")
    remote=git("remote","get-url","origin")
    check_private(remote)
    branch=git("branch","--show-current")
    if not branch or git("status","--porcelain") or git("rev-parse","HEAD")!=expected_head:
        raise ValueError("canonical archive checkout must be clean at exact approved commit")
    answer=git("ls-remote","origin","refs/heads/"+branch)
    if answer.split()!=[expected_head,"refs/heads/"+branch]:
        raise ValueError("canonical archive remote commit differs")

def bind(store,root,archive,*,initialize=False,expected_head=None):
    """Bind an open store to a verified pointer under the shared writer lease."""
    root=Path(root).resolve()
    if initialize:
        if (root/"CURRENT.json").exists():raise ValueError("checkpoint already initialized")
        canonical_archive(archive,expected_head)
        store.import_archive(archive)
        count=store.db.execute("SELECT count(*) FROM targets").fetchone()[0]
        if not count or store.db.execute("SELECT count(*) FROM targets WHERE origin!='archive'").fetchone()[0]:
            raise ValueError("initial registry is empty or contains uncommitted numbering")
        gen=commit(store,root,0)
    else:
        canonical_archive(archive,expected_head)
        m,_=verify(root)
        gen=m["generation"]
        if store.getmeta("checkpoint_generation")!=gen:raise ValueError("stale local state; restore into fresh workspace")
        mapping=sorted((str(a),str(o)) for a,o in store.db.execute("SELECT alias,oid FROM targets"))
        if digest(mapping)!=m["registry_sha256"]:raise ValueError("local registry diverges from checkpoint; reconcile before allocation")
        # A canonical archive must include every previously archived target.
        archived={a for a, in store.db.execute("SELECT alias FROM targets WHERE origin='archive'")}
        store.import_archive(archive)
        # The import audit identifies recognised folders; require them on disk,
        # with a matching metadata file, for all prior archive-owned identities.
        for a in archived:
            r=store.db.execute("SELECT row_json FROM targets WHERE alias=?",(a,)).fetchone()
            f=Path(archive)/json.loads(r[0])["folder"]/"target.json"
            if not f.is_file() or f.is_symlink():
                raise ValueError("canonical archive incomplete")
    def advance():
        nonlocal gen
        try:
            gen=commit(store,root,gen)
        except BaseException:
            store.allocation_checkpoint=None
            raise
    store.allocation_checkpoint=advance
    return advance
