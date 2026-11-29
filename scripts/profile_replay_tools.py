"""Small measured catalog/fallback and actual FITS-cutout cost pilot."""
import io,json,hashlib,time,platform
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,requests
from astropy.io import fits
from astroscout.data import scientific_lookup as q
from astroscout.subtraction import subtract
OUT=Path("provider-profile");OUT.mkdir(exist_ok=True)
rows=[];http=[];fits_cost=[]
def now():return datetime.now(timezone.utc).isoformat()
class Session:
 def __init__(self,provider,probe):self.provider=provider;self.probe=probe
 def get(self,url,**kwargs):
  start=time.monotonic();d={"provider":self.provider,"probe":self.probe,"url":url,"started_utc":now()}
  try:
   r=requests.get(url,**kwargs);d.update(status=r.status_code,retry_after=r.headers.get("Retry-After"),bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest());return r
  except Exception as e:d["error"]=type(e).__name__;raise
  finally:d["seconds"]=time.monotonic()-start;http.append(d)
def persist():
 for name,data in (("provider-probes.json",rows),("http.json",http),("fits-cost.json",fits_cost)):
  (OUT/name).write_text(json.dumps(data,indent=2)+"\n")
points=[(210.9107,54.3117),(148.8882,69.0653),(10.6847,41.269),(150.1163,2.2058),(53.15,-27.8)]
from concurrent.futures import ThreadPoolExecutor
def one(probe,provider,fn):
 t=time.monotonic();start=now()
 try:r=fn(Session(provider,probe));state=r.get("state");error=r.get("error")
 except Exception as e:state="unavailable";error=type(e).__name__
 return {"probe":probe,"provider":provider,"started_utc":start,"seconds":time.monotonic()-t,"state":state,"error":error}
for k,(ra,dec) in enumerate(points):
 g=q.adql(ra,dec,5,"gaiadr3.gaia_source","source_id,ra,dec","ra","dec")
 gv=q.adql(ra,dec,5,'"I/355/gaiadr3"',"*","RA_ICRS","DE_ICRS")
 s=q.adql(ra,dec,5,"basic","main_id,ra,dec,otype","ra","dec")
 # Do not repeat the TNS 403 from the preceding pilot; retain that logged profile.
 tasks=[("Gaia",lambda ses:q.tap(q.GAIA,g,"gaia",session=ses)),
        ("Gaia_VizieR",lambda ses:q.tap(q.VIZIER,gv,"gaia_vizier",session=ses)),
        ("SIMBAD",lambda ses:q.tap(q.SIMBAD,s,"simbad",session=ses)),
        ("SIMBAD_mirror",lambda ses:q.tap(q.SIMBAD_MIRROR,s,"simbad_mirror",session=ses)),
        ("NED",lambda ses:q.tap(q.NED,q.adql(ra,dec,5,"objdir","ra,dec","ra","dec"),"ned",session=ses)),
        ("Pan-STARRS",lambda ses:q.panstarrs(ra,dec,5,session=ses)),
        ("SkyBoT",lambda ses:q.skybot(ra,dec,2459900.5,"I41",session=ses))]
 with ThreadPoolExecutor(max_workers=4) as ex:rows.extend(ex.map(lambda p:one(k,*p),tasks))
 print("probe",k,[(x["provider"],x["state"],x["error"],round(x["seconds"],3)) for x in rows if x["probe"]==k],flush=True);persist()
 time.sleep(1)
# Real public Fink FITS science/template stamps. Kernel runtime excludes network,
# file parsing and registration, uses explicitly assumed circular PSF widths.
for oid in ("ZTF21aaxtctv","ZTF18abkifng"):
 try:
  pair=[]
  for kind in ("Science","Template"):
   t=time.monotonic();r=requests.post("https://api.ztf.fink-portal.org/api/v1/cutouts",json={"objectId":oid,"kind":kind,"output-format":"FITS"},timeout=(6,20))
   http.append({"provider":"Fink_FITS","oid":oid,"kind":kind,"seconds":time.monotonic()-t,"status":r.status_code,"retry_after":r.headers.get("Retry-After"),"sha256":hashlib.sha256(r.content).hexdigest()});r.raise_for_status()
   with fits.open(io.BytesIO(r.content),ignore_missing_simple=True) as h:
    a=np.asarray(h[0].data,dtype=np.float32)
   a=a-np.nanmedian(a);sig=1.4826*np.nanmedian(np.abs(a));pair.append((a,np.full(a.shape,max(float(sig)**2,1e-6),dtype=np.float32),hashlib.sha256(r.content).hexdigest()))
  (a,va,ha),(b,vb,hb)=pair
  if a.shape!=b.shape or a.ndim!=2:raise ValueError("shape mismatch")
  mask=~np.isfinite(a)|~np.isfinite(b)
  for method in ("psf","zogy"):
   for repeat in range(5):
    t=time.perf_counter();r=subtract(a,b,va,vb,mask,1.25,1.5,method)
    fits_cost.append({"oid":oid,"method":method,"repeat":repeat,"seconds":time.perf_counter()-t,"state":"completed","shape":list(a.shape),"science_sha256":ha,"template_sha256":hb,"assumed_sigma_px":[1.25,1.5],"scope":"real FITS cutout subtraction kernel only","platform":platform.platform()})
 except Exception as e:fits_cost.append({"oid":oid,"state":"unavailable","error":type(e).__name__})
 persist()
print("FITS",fits_cost,flush=True)
