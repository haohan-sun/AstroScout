"""Public ZTF image-pair provenance and repeatable detection on alert cutouts."""
import hashlib,io,json,platform,time
from pathlib import Path
from dataclasses import asdict
import requests,numpy as np
from astropy.io import fits
from astroscout.pipeline import PreparedPair,run_prepared
from astroscout.imaging import valid_wcs
OUT=Path("public-image-evidence");OUT.mkdir(exist_ok=True)
OID="ZTF23aaklqou"
BASE="https://api.ztf.fink-portal.org/api/v1/"
report={"objectId":OID,"designation":"SN 2023ixf","archive":BASE,"scope":"alert cutout pair, not full quadrant","platform":platform.platform(),"downloads":[],"results":[]}
def persist(): (OUT/"provenance.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
def get(kind,candid):
 p={"objectId":OID,"kind":kind,"output-format":"FITS"}
 if candid:p["candid"]=str(candid)
 t=time.monotonic();r=requests.post(BASE+"cutouts",json=p,timeout=(6,30))
 d={"kind":kind,"request":p,"url":r.url,"http":r.status_code,"seconds":time.monotonic()-t,"sha256":hashlib.sha256(r.content).hexdigest(),"bytes":len(r.content)}
 report["downloads"].append(d);persist();r.raise_for_status()
 path=OUT/(kind.lower()+".fits");path.write_bytes(r.content)
 with fits.open(io.BytesIO(r.content),ignore_missing_simple=True) as h:
  a=np.array(h[0].data,dtype=np.float32); hdr=h[0].header.copy()
 d["header"]={k:hdr.get(k) for k in ["TELESCOP","INSTRUME","ORIGIN","OBSERVER","OBJECT","DATE-OBS","MJD-OBS","FILTER","CANDID","ZTFID","CTYPE1","CTYPE2","CRVAL1","CRVAL2","CRPIX1","CRPIX2"]}
 d["shape"]=list(a.shape);d["file"]=path.name
 (OUT/(kind.lower()+"-header.txt")).write_text(hdr.tostring(sep="\n",endcard=True,padding=False))
 persist();return a,hdr
try:
 r=requests.post(BASE+"objects",json={"objectId":OID,"columns":"i:candid,i:jd,i:ra,i:dec,i:fid,i:magpsf,i:isdiffpos","output-format":"json"},timeout=(6,30));r.raise_for_status()
 rows=r.json();(OUT/"public-alerts.json").write_text(json.dumps(rows,indent=2))
 # choose first positive detection in May 2023, deterministic, no outcome selection
 good=[x for x in rows if str(x.get("i:isdiffpos")).lower() in ("t","true","1") and x.get("i:candid") and x.get("i:jd")]
 if not good:raise ValueError("no positive alert")
 row=min(good,key=lambda x:float(x["i:jd"]));candid=str(row["i:candid"])
 if not candid.isdigit():raise ValueError("inexact candid")
 report["alert"]=row;report["alert_response_sha256"]=hashlib.sha256(r.content).hexdigest()
 a,h=get("Science",candid);b,hb=get("Template",candid)
 try:get("Difference",candid)
 except Exception as e:report["difference_download_error"]=type(e).__name__
 if a.ndim!=2 or a.shape!=b.shape:raise ValueError("shape")
 mask=~np.isfinite(a)|~np.isfinite(b)
 def bg(x):
  med=np.nanmedian(x);s=1.4826*np.nanmedian(np.abs(x-med))
  if not np.isfinite(s) or s<=0:raise ValueError("invalid noise")
  return x-med,np.full(x.shape,float(s)**2,dtype=np.float32)
 a,va=bg(a);b,vb=bg(b)
 w=valid_wcs(h,a.shape)
 # broker cutouts have a common nominal target center. Without WCS or
 # a verified registration, offsets are relative to stamp center only.
 cx=(a.shape[1]-1)/2;cy=(a.shape[0]-1)/2
 pair=PreparedPair(a,b,va,vb,mask,1.25,1.5,w,{"zeropoint":None,"registration_rms_pixels":None})
 report["assumptions"]={"same_candid_requested":candid,"alignment":"broker cutout grid; no independent registration or flux-scale fit","sigma_px":[1.25,1.5],"threshold":5,"offset":"stamp center in pixels","wcs_valid":w is not None}
 for method in ("threshold","psf","zogy"):
  t=time.perf_counter();rr=run_prepared(pair,method,5)
  near=min(rr.candidates,key=lambda x:(x.x-cx)**2+(x.y-cy)**2,default=None)
  d={"method":method,"candidates":len(rr.candidates),"seconds":time.perf_counter()-t,"nearest_center_px":float(np.hypot(near.x-cx,near.y-cy)) if near else None,"snr":near.snr if near else None,"candidate":asdict(near) if near else None,"within_2px":bool(near and np.hypot(near.x-cx,near.y-cy)<=2)}
  report["results"].append(d)
  if method=="zogy":np.savez_compressed(OUT/"panels.npz",science=a,reference=b,difference=rr.difference)
  persist()
 print("IMAGE_RESULT",json.dumps(report),flush=True)
except Exception as e:
 report["error"]=type(e).__name__+": "+str(e);persist();print("IMAGE_ERROR",report["error"],flush=True)
