"""Locally staged, checksum-pinned Milliquas v8 cone index.

Only a complete official v8 text distribution is accepted in production.
No private coordinates are sent anywhere by this module.
"""
import argparse
import hashlib
import math
from pathlib import Path
import zipfile
import numpy as np
from scipy.spatial import cKDTree
from .data.scientific_lookup import validate,stamp
from .review_agent import atomic

RELEASE="Milliquas v8 (2023)"
CUTOFF="2023-06-30"
URL="https://www.quasars.org/milliquas.zip"
COUNT=1021800
MAX_ZIP=64*1024*1024
MAX_TEXT=205*1024*1024

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def vectors(ra,dec):
    a,d=np.deg2rad(ra),np.deg2rad(dec)
    return np.column_stack((np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)))

class Milliquas:
    def __init__(self,path,expected_sha256):
        path=Path(path)
        if not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or path.stat().st_size>MAX_ZIP or digest(path)!=expected_sha256:
            raise ValueError("unverified Milliquas archive")
        self.sha256=expected_sha256
        self.ra=np.empty(COUNT);self.dec=np.empty(COUNT);self.names=[];self.types=[]
        with zipfile.ZipFile(path) as z:
            entries=[x for x in z.infolist() if Path(x.filename).name.lower()=="milliquas.txt" and not x.is_dir()]
            if len(entries)!=1 or entries[0].file_size>MAX_TEXT:
                raise ValueError("invalid Milliquas archive members")
            with z.open(entries[0]) as f:
                for i,line in enumerate(f):
                    if i>=COUNT or len(line)>192 or len(line.rstrip(b"\r\n"))<55:
                        raise ValueError("invalid catalogue record")
                    a,d=float(line[:11]),float(line[12:23])
                    validate(a,d,1)
                    name=line[25:50].decode("ascii").strip()
                    kind=line[51:55].decode("ascii").strip()
                    if not name or not kind:raise ValueError("missing catalogue identity")
                    self.ra[i],self.dec[i]=a,d
                    self.names.append(name);self.types.append(kind)
            # Reading through EOF also checks ZIP member CRC.
        if len(self.names)!=COUNT:raise ValueError("incomplete catalogue")
        self.xyz=vectors(self.ra,self.dec)
        self.tree=cKDTree(self.xyz)
    def query(self,ra,dec,radius=5):
        validate(ra,dec,radius)
        xyz=vectors([ra],[dec])[0]
        chord=2*math.sin(math.radians(radius/3600)/2)
        matches=[]
        for i in self.tree.query_ball_point(xyz,chord+1e-14):
            sep=math.degrees(2*math.asin(min(1.,float(np.linalg.norm(self.xyz[i]-xyz))/2)))*3600
            if sep<=radius+1e-7:
                matches.append({"name":self.names[i],"type":self.types[i],"ra":float(self.ra[i]),"dec":float(self.dec[i]),"separation_arcsec":sep})
        matches.sort(key=lambda x:(x["separation_arcsec"],x["name"]))
        return stamp("milliquas_v8_local","match" if matches else "snapshot_no_match_only",
                     results=matches[:50],truncated=len(matches)>50,sha256=self.sha256,release=RELEASE,
                     coverage_through_utc=CUTOFF,source_url=URL,query_schema="catalogue-cone-v1",
                     query_ra_deg=ra,query_dec_deg=dec,radius_arcsec=radius,
                     scope="historical catalogue membership only; not current AGN exclusion")

def staged(root):
    from .review_agent import read
    root=Path(root)
    meta=read(root/"milliquas.json")
    if meta.get("release")!=RELEASE or meta.get("source_url")!=URL:
        raise ValueError("unverified release manifest")
    return Milliquas(root/"milliquas.zip",meta["sha256"])

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--sha256",required=True,help="Operator verified exact archive checksum")
    a=p.parse_args(argv)
    index=Milliquas(a.root/"milliquas.zip",a.sha256)
    atomic(a.root/"milliquas.json",{"release":RELEASE,"source_url":URL,"sha256":index.sha256,"rows":len(index.names),"coverage_through_utc":CUTOFF})
    print("Validated",len(index.names),"rows")
if __name__=="__main__":main()
