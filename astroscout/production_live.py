"""Version-scoped native image review and immutable source-specific FITS cache."""
from __future__ import annotations
import hashlib
import io
import math
import os
import time
from pathlib import Path
from . import review_agent as ra
from . import candidate_review as policy

def mask_check(header,mask,core):
    """Rubin plane bits are dynamic. No inferred hard-coded bit mapping."""
    import numpy as np
    names={}
    for key in header:
        if key.startswith("MP_"):
            value=header[key]
            if isinstance(value,int) and not isinstance(value,bool) and 0<=value<32:
                names[key[3:].upper()]=value
    values=np.asarray(mask)[core].astype("uint64")
    if not values.size:
        return False,sorted(names)
    known=0
    for bit in names.values():
        known|=1<<bit
    allowed=0
    for k in ("DETECTED","DETECTED_NEGATIVE"):
        if k in names:
            allowed|=1<<names[k]
    # Unknown nonzero bits fail; zero pixels are unmasked even without schema.
    observed=int(np.bitwise_or.reduce(values))
    return observed & ~known == 0 and observed & ~allowed == 0,sorted(names)

def native_diagnostics(raw,row):
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from .transient_evidence import fit_stamp
    with fits.open(io.BytesIO(raw),memmap=False) as hd:
        im=np.asarray(hd[0].data,float)
        if im.ndim!=2 or im.size>1000000 or not {"UNCERT","PSFIMAGE","MASKPLANE"}<={h.name for h in hd}:
            raise ValueError("native PSF/variance/mask required")
        hdr=hd[0].header
        target=SkyCoord(float(row["r:ra"])*u.deg,float(row["r:dec"])*u.deg)
        w=WCS(hdr)
        astrometry=False
        if w.has_celestial:
            x,y=w.celestial.world_to_pixel(target)
            x,y=float(x),float(y)
            if math.isfinite(x) and math.isfinite(y) and 3<=x<im.shape[1]-3 and 3<=y<im.shape[0]-3:
                center=(x,y)
                astrometry=True
            else:
                raise ValueError("alert position outside stamp")
        else:
            center=(float(hdr.get("CRPIX1",(im.shape[1]+1)/2))-1,float(hdr.get("CRPIX2",(im.shape[0]+1)/2))-1)
        yy,xx=np.indices(im.shape)
        core=np.hypot(xx-center[0],yy-center[1])<=3
        mask=np.asarray(hd["MASKPLANE"].data)
        if mask.shape!=im.shape:
            raise ValueError("mask geometry mismatch")
        merged=hdr.copy()
        merged.update(hd["MASKPLANE"].header)
        mask_ok,planes=mask_check(merged,mask,core)
        result=fit_stamp(im,hd["UNCERT"].data,hd["PSFIMAGE"].data,center)
        # Native fitting may return nonfinite BIC for malformed data.
        result=ra.json_native(result)
        return dict(result,astrometry_verified=astrometry,mask_verified=bool(mask_ok),mask_planes=planes,
                    native_psf=True)

class ImageCache:
    def __init__(self,root,budget=6,archive=None):
        self.root=Path(root)
        self.budget=budget
        self.archive=archive
        self.original_retry_after=0.
    def get(self,survey,oid,sid,kind):
        from .survey_engine import FINK
        from .data.catalogs import fink_cutout
        import requests
        if not sid.isdigit() or not policy.OID.fullmatch(oid):
            raise ValueError("invalid source identity")
        folder=self.root/survey/oid/sid
        path=folder/(kind.lower()+".fits")
        side=path.with_suffix(".json")
        if path.exists() and side.exists():
            raw=path.read_bytes()
            m=ra.read(side)
            if m.get("sha256")==hashlib.sha256(raw).hexdigest() and m.get("source_id")==sid and m.get("kind")==kind:
                return raw,m
        if survey=="rubin":
            response=requests.post(FINK+"cutouts",json={"diaSourceId":sid,"kind":kind,"output-format":"FITS"},
                                   timeout=(6,20))
            response.raise_for_status()
            raw=response.content
        else:
            raw=fink_cutout(oid,kind,candid=int(sid),timeout=20)
        if not raw.startswith(b"SIMPLE") or len(raw)>10_000_000:
            raise ValueError("invalid FITS response")
        folder.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp,path)
        m={"survey":survey,"oid":oid,"source_id":sid,"kind":kind,"sha256":hashlib.sha256(raw).hexdigest(),
           "bytes":len(raw)}
        ra.atomic(side,m)
        return raw,m

    def inspect(self,row,snap):
        from . import survey_engine as se
        from .transient_evidence import combine_image_evidence
        from .ztf_stamp import inspect_difference
        from astropy.io import fits
        survey,oid=row["survey"].lower(),row["object_id"]
        good=[r for r in snap["rows"] if (se.valid(r) if survey=="rubin" else se.ztf_quality(r))]
        def key(r):
            return str(r["r:diaSourceId" if survey=="rubin" else "candid"])
        def night(r):
            return int(r["r:visit"])//100000 if survey=="rubin" else int(float(r["mjd"])-.5)
        # Prefer chronological spread, then fill remaining alerts on later runs.
        good=sorted(good,key=lambda r:(night(r),key(r)))
        order=good[::2]+good[1::2]
        items=[]
        new=0
        for r in order:
            sid=key(r)
            cache=self.root/survey/oid/sid/"diagnostics.json"
            version=policy.digest(r)
            try:
                prior=ra.read(cache)
                if prior.get("row_digest")==version and prior.get("status")!="unavailable" and (survey!="ztf" or prior.get("packet_identity_verified") is True):
                    items.append(prior);continue
            except (OSError,ValueError):
                pass
            if new>=self.budget:
                continue
            new+=1
            d={"source_id":sid,"night":night(r),"visit":str(r.get("r:visit",sid)),"row_digest":version}
            try:
                if survey=="ztf":
                    from .ztf_original import acquire
                    original=acquire(self.archive,cache.parent,oid,r,remote=time.monotonic()>=self.original_retry_after)
                    if any(a.get("state")=="rate_limited" for a in original.get("attempts",[])):
                        self.original_retry_after=time.monotonic()+300
                    if original.get("packet_identity_verified"):
                        d.update(original)
                        if original["triplet_complete"] and original.get("status")!="unavailable":
                            ra.atomic(cache,d)
                        items.append(d)
                        continue
                    d["original_alert_attempt"]=original
                raw,meta=self.get(survey,oid,sid,"Difference")
                if survey=="rubin":
                    result=native_diagnostics(raw,r)
                else:
                    with fits.open(io.BytesIO(raw),memmap=False) as hd:
                        result=inspect_difference(hd[0].data.squeeze())
                    result.update(astrometry_verified=False,mask_verified=False)
                # Acquire science/template as evidence independently of morphology.
                triplet={"Difference":meta}
                for kind in ("Science","Template"):
                    try:
                        _,triplet[kind]=self.get(survey,oid,sid,kind)
                    except Exception as exc:
                        triplet[kind]={"state":"unavailable","error":type(exc).__name__}
                d.update(result,triplet=triplet)
                d["triplet_complete"]=all("sha256" in triplet[k] for k in triplet)
                if not d["triplet_complete"]:
                    d["status"]="unavailable"
                else:
                    ra.atomic(cache,d)
            except Exception as exc:
                d.update(status="unavailable",error=type(exc).__name__)
            items.append(d)
        summary=combine_image_evidence(items)
        missing=len(good)-sum(x.get("status")!="unavailable" for x in items)
        return {"state":summary["state"] if good and not missing else "incomplete",
                "response":items,"summary":summary,"available_sources":len(good),"missing_sources":missing,
                "defer_retry":survey=="ztf" and time.monotonic()<self.original_retry_after}

class ProductionLive(ra.Live):
    def __init__(self,work,observers,*,image_budget=6,archive=None):
        super().__init__(work,observers)
        self.cache=ImageCache(work,budget=image_budget,archive=archive)
        from .epoch_cache import EpochCache
        self.epoch_cache=EpochCache(Path(work)/"_epoch_cache")
        self._milliquas=None
        self._milliquas_failed=False
    def epoch_lookup(self,ra,dec,jd,observer):
        return self.epoch_cache.query(float(ra),float(dec),float(jd),observer)
    def __call__(self,task,row,snap):
        if task=="image" and ra.version(row,snap):
            return self.cache.inspect(row,snap)
        result=super().__call__(task,row,snap)
        if task=="broker_crosscheck" and row["survey"].lower()=="rubin":
            from .extra_sources import lasair_rubin
            other=lasair_rubin(row["object_id"],snap.get("rows",[]))
            result={"state":other["state"],"response":other,
                    "mirror_context":result,"scope":"same survey; independent broker, not independent exposure"}
        if task=="catalogs":
            from .data import scientific_lookup as sl
            pos=(snap.get("review") or {}).get("position") or snap.get("position") or {}
            x,y=pos.get("ra_deg",pos.get("ra")),pos.get("dec_deg",pos.get("dec"))
            if x is not None and y is not None and isinstance(result.get("response"),dict):
                from .milliquas import RELEASE,CUTOFF,staged
                if self._milliquas is None and not self._milliquas_failed:
                    try:
                        self._milliquas=staged(Path(self.work)/"_catalogs")
                    except Exception:
                        self._milliquas_failed=True
                attempts=[]
                if self._milliquas is not None:
                    attempts.append(self._milliquas.query(x,y,5))
                if not attempts or attempts[0].get("truncated"):
                    q=sl.catalogue_route(x,y,5,(sl.VIZIER,'"VII/294/catalog"',"*","RAJ2000","DEJ2000","Name","vizier_milliquas"),sl.requests)
                    if sl.usable_catalog(q):
                        q.update(release=RELEASE,coverage_through_utc=CUTOFF,
                                 scope="historical catalogue membership only; not current AGN exclusion")
                        if q["state"]=="no_match":q["state"]="snapshot_no_match_only"
                    attempts.append(q)
                result["response"]["milliquas"]=attempts
                from .extra_sources import extra_catalogs
                extras=extra_catalogs(x,y)
                result["response"].update(extras)
                # Additional sources are tracked explicitly; no-match is not assumed coverage.
                for source,extra_attempts in extras.items():
                    if not any(a.get("state") in ("match","no_match") and not a.get("truncated") for a in extra_attempts):
                        result["state"]="incomplete"
                        result.setdefault("missing",[]).append(source)
                # Historical absence alone does not prove current AGN absence.
                if not any(sl.usable_catalog(a) or sl.milliquas_snapshot_negative(a) for a in attempts):
                    result["state"]="incomplete"
                    result.setdefault("missing",[]).append("milliquas")
        if task=="tns" and result.get("state")=="match" and result.get("response",{}).get("authority")=="official_api":
            from .data.catalogs import tns_object
            objects=[]
            for attempt in result["response"].get("attempts",[]):
                if attempt.get("provider")!="tns_authenticated":
                    continue
                for candidate in attempt.get("results",[])[:20]:
                    name=candidate.get("objname")
                    if not isinstance(name,str) or not policy.TNS_NAME.fullmatch(name):
                        continue
                    try:
                        obj=tns_object(name)
                        objects.append(dict(obj,objname=name))
                    except Exception:
                        continue
            result["response"]["objects"]=objects
            if not objects:
                result["state"]="incomplete"
        return result
