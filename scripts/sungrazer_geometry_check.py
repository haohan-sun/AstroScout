"""Read-only explicit candidate geometry check using original public FITS."""
import argparse,json
from pathlib import Path
from astroscout.sungrazer import load
from astroscout.sungrazer_geometry import known_solar_system,star_catalog_check,associate
def inputs(root,camera,track):
    names={o["frame"] for o in track["observations"]}
    if any(Path(n).name!=n for n in names):raise ValueError("unsafe frame name")
    return [load(root/n,camera) for n in sorted(names)]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera",required=True);p.add_argument("--fits",type=Path,required=True)
    p.add_argument("--track",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--target",type=int,action="append",default=[]);p.add_argument("--stars",action="store_true")
    p.add_argument("--other-camera");p.add_argument("--other-fits",type=Path);p.add_argument("--other-track",type=Path)
    a=p.parse_args()
    if a.output.exists():p.error("choose a new output")
    tr=json.loads(a.track.read_text(encoding="utf-8"));fs=inputs(a.fits,a.camera,tr);result={}
    if a.target:result["solar_system"]=known_solar_system(fs,tr["observations"],a.target)
    if a.stars:result["stars"]=star_catalog_check(fs,tr["observations"])
    if any((a.other_camera,a.other_fits,a.other_track)):
        if not all((a.other_camera,a.other_fits,a.other_track)):p.error("provide all three other-camera inputs")
        other=json.loads(a.other_track.read_text(encoding="utf-8"))
        result["association"]=associate(fs,tr,inputs(a.other_fits,a.other_camera,other),other)
    if not result:p.error("request at least one check")
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
