"""Resumable local coronagraph batch screening; no network or reporting."""
import argparse,hashlib,json
from pathlib import Path
from .review_agent import atomic
from . import sungrazer
from .candidate_review import digest

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def run(root,output,*,limit=12,beam=False,stack=False):
    root=Path(root).resolve();output=Path(output).resolve()
    if not root.is_dir() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("separate input and output directories required")
    if not 4<=limit<=sungrazer.MAX_FRAMES:raise ValueError("frame limit")
    output.mkdir(parents=True,exist_ok=True)
    result={}
    for camera in sungrazer.INSTRUMENTS:
        folder=root/camera
        if not folder.is_dir():continue
        if folder.is_symlink():raise ValueError("symlink input directory")
        files=sorted(p for p in folder.iterdir() if p.suffix.lower() in (".fits",".fts"))
        files=files[-limit:]
        if len(files)<(4 if camera=="c3" else 5):
            result[camera]={"state":"insufficient_frames","frames":len(files)};continue
        if any(p.is_symlink() or not p.is_file() or p.stat().st_size>sungrazer.MAX_BYTES for p in files):
            raise ValueError("unsafe FITS input")
        from . import __version__
        spec={"schema":1,"version":__version__,"camera":camera,"beam":beam,"stack":stack,
              "code":{name:sha(Path(__file__).with_name(name)) for name in ("sungrazer.py","sungrazer_stack.py","sungrazer_beam.py")},
              "files":[{"name":p.name,"sha256":sha(p)} for p in files]}
        key=digest(spec);dest=output/(camera+"-"+key+".json")
        if dest.exists():
            if dest.is_symlink():raise ValueError("unsafe output")
            data=json.loads(dest.read_text(encoding="utf-8"))
            if data["spec"]!=spec or digest(data["result"])!=data["digest"]:raise ValueError("cached result integrity")
            result[camera]={"state":"reused","file":dest.name};continue
        from .sungrazer_stack import StackConfig
        data=sungrazer.search(files,camera,stack_config=StackConfig() if stack else None,beam_search=beam)
        if [sha(p) for p in files]!=[v["sha256"] for v in spec["files"]]:raise ValueError("input changed during search")
        data["report_allowed"]=False
        atomic(dest,{"spec":spec,"result":data,"digest":digest(data)})
        result[camera]={"state":"screened","file":dest.name}
    return {"cameras":result,"report_allowed":False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int,default=12);p.add_argument("--beam-search",action="store_true")
    p.add_argument("--shift-and-stack",action="store_true")
    a=p.parse_args();print(json.dumps(run(a.input,a.output,limit=a.limit,beam=a.beam_search,stack=a.shift_and_stack),indent=2))
if __name__=="__main__":main()
