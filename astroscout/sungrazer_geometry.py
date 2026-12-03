"""Observer-aware geometric evidence. Positive matches are hypotheses, never clearance.

HCI geometry follows solar-north and solar-west conventions. SOHO geometric
observer vectors are obtained from JPL; CCOR HCI header units are checked
against DSUN_OBS. Approximate light travel time and astrometric error floors
are not a precision orbit solution.
"""
import csv,hashlib,math,re
from datetime import datetime
import numpy as np
from astropy.time import Time
import requests

AU=149597870.7
RSUN=695700.
C=299792.458
ARC=180/math.pi*3600
# Mean J2000 solar equator, ascending node on the ecliptic.
NODE,INC=np.deg2rad([75.76,7.25])
X=np.array([np.cos(NODE),np.sin(NODE),0.])
Z=np.array([np.sin(INC)*np.sin(NODE),-np.sin(INC)*np.cos(NODE),np.cos(INC)])
ROT=np.array([X,np.cross(Z,X),Z])
API="https://ssd.jpl.nasa.gov/api/horizons.api"

def vectors(target,center,epochs,*,correction="NONE",session=requests):
    """Strict numeric Horizons IDs, TDB epochs, km, ecliptic J2000 vectors."""
    if not all(re.fullmatch(r"-?\d{1,10}",str(v)) for v in (target,center)) or correction not in ("NONE","LT+S"):
        raise ValueError("explicit numeric Horizons target and center required")
    times=Time(list(epochs),format="unix",scale="utc").tdb.jd
    if not 1<=len(times)<=24 or not np.isfinite(times).all() or len(set(times))!=len(times):raise ValueError("invalid epochs")
    command=str(target);comet=None
    if 1000000<=int(target)<2000000:
        # SPK IDs are not Horizons record numbers. Resolve the exact comet
        # identity first and use its primary designation, latest apparition.
        lookup="https://ssd.jpl.nasa.gov/api/horizons_lookup.api"
        with session.get(lookup,params={"sstr":str(target),"group":"com"},timeout=(8,20),allow_redirects=False,stream=True) as r:
            if r.status_code!=200:raise ValueError("comet lookup unavailable")
            blob=bytearray()
            for b in r.iter_content(65536):
                blob.extend(b)
                if len(blob)>200000:raise ValueError("comet lookup cap")
        import json
        d=json.loads(blob)
        found=[v for v in d.get("result",[]) if str(v.get("spkid"))==str(target)]
        if len(found)!=1 or not re.fullmatch(r"[A-Za-z0-9 /-]{1,30}",str(found[0].get("pdes",""))):raise ValueError("unresolved comet SPK ID")
        comet=found[0]
        command="DES="+comet["pdes"]+";CAP"
    params={"format":"json","COMMAND":f"'{command}'","CENTER":f"'500@{center}'","EPHEM_TYPE":"VECTORS",
            "TLIST":" ".join(f"'{t:.12f}'" for t in times),"TLIST_TYPE":"JD","OUT_UNITS":"KM-S",
            "REF_PLANE":"ECLIPTIC","REF_SYSTEM":"ICRF","VEC_CORR":correction,"VEC_TABLE":"1","CSV_FORMAT":"YES"}
    with session.get(API,params=params,timeout=(8,30),allow_redirects=False,stream=True) as r:
        if r.status_code!=200:raise ValueError(f"Horizons HTTP {r.status_code}")
        raw=bytearray()
        for b in r.iter_content(65536):
            raw.extend(b)
            if len(raw)>2_000_000:raise ValueError("Horizons response cap")
    import json
    d=json.loads(raw);s=d.get("result","")
    if d.get("error") or not all(x in s for x in ("$$SOE","$$EOE")):raise ValueError("Horizons ephemeris unavailable")
    for key,v in (("Target body name",target),("Center body name",center)):
        line=next((x for x in s.splitlines() if x.startswith(key+":")),"")
        if key=="Target body name" and comet is not None:
            name=line.split(":",1)[-1].split("{",1)[0].strip()
            if not (name.startswith(comet["pdes"]+"/") or name.startswith(comet["pdes"]+" ")) or comet["name"].casefold() not in name.casefold():
                raise ValueError("Horizons comet identity mismatch")
            continue
        if not re.search(r"\("+re.escape(str(v))+r"\)",line):
            # Numeric small-body identifiers may be returned in a different
            # format. Do not silently accept an ambiguous object.
            raise ValueError("Horizons identity mismatch: "+key)
    section=s.split("$$SOE",1)[1].split("$$EOE",1)[0]
    rows=[]
    for row in csv.reader(section.strip().splitlines()):
        if not row:continue
        a=float(row[0]);v=np.asarray([float(x) for x in row[2:5]])
        if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError("invalid vector")
        rows.append((a,v))
    if len(rows)!=len(times):raise ValueError("missing ephemeris epochs")
    out=[]
    for t in times:
        m=[v for a,v in rows if abs(a-t)<5e-8]
        if len(m)!=1:raise ValueError("ephemeris epoch mismatch")
        out.append(m[0])
    return np.asarray(out),{"provider":"JPL Horizons","target":str(target),"center":str(center),"correction":correction,
                            "sha256":hashlib.sha256(raw).hexdigest(),"source_url":API,"epochs":list(map(float,epochs)),
                            "comet_resolution":{"primary_designation":comet["pdes"],"name":comet["name"],"lookup_sha256":hashlib.sha256(blob).hexdigest()} if comet is not None else None}

def header_observer(frame):
    if frame.camera not in ("ccor1","ccor2"):raise ValueError("SOHO requires external observer ephemeris")
    h=frame.header
    expected={"ccor1":"GOES-19","ccor2":"SOLAR-1"}[frame.camera]
    if str(h.get("OBSERVER"))!=expected:raise ValueError("observer identity mismatch")
    v=np.array([float(h[k]) for k in ("HCIX_OBS","HCIY_OBS","HCIZ_OBS")])
    d=float(h["DSUN_OBS"])/1000
    if not np.isfinite(v).all() or not .8*AU<d<1.2*AU:raise ValueError("invalid observer coordinates")
    choices=[(v*f,f) for f in (.001,1.) if abs(np.linalg.norm(v*f)-d)<.0001*d]
    if len(choices)!=1:raise ValueError("observer unit ambiguity")
    return choices[0][0],{"source":"FITS HCI checked against DSUN_OBS","unit_factor_to_km":choices[0][1],"sha256":frame.digest}

def basis(observer):
    r=np.asarray(observer,float);r=r/np.linalg.norm(r)
    west=np.cross([0.,0.,1.],r);west/=np.linalg.norm(west)
    north=np.cross(r,west)
    return -r,west,north

def ray(observer,xy):
    a,b=np.asarray(xy,float)/ARC
    forward,west,north=basis(observer)
    return np.cos(b)*(np.cos(a)*forward+np.sin(a)*west)+np.sin(b)*north

def project(observer,vector):
    f,w,n=basis(observer);v=np.asarray(vector,float);v=v/np.linalg.norm(v)
    return np.array([math.atan2(v@w,v@f),math.asin(np.clip(v@n,-1,1))])*ARC

def observer_rows(frames):
    if not frames or len({f.camera for f in frames})!=1:raise ValueError("one instrument per observer query")
    if frames[0].camera in ("c2","c3"):
        v,receipt=vectors(-21,10,[f.t for f in frames])
        return {f.digest:(ROT@x,receipt) for f,x in zip(frames,v)}
    return {f.digest:header_observer(f) for f in frames}

def known_solar_system(frames,observations,targets,*,tolerance_arcsec=60.):
    """Compare explicit known Horizons IDs at exact exposure midpoints.

    SOHO uses aberration/light-time corrected Sun and target vectors.
    CCOR uses its actual header observer and a two-pass light-time model
    without stellar aberration. A no-match applies ONLY to queried IDs.
    """
    if not 1<=len(targets)<=16 or not 0<tolerance_arcsec<=300:raise ValueError("bounded target list required")
    by={f.digest:f for f in frames};pairs=[]
    for o in observations:
        f=by.get(o["sha256"])
        if f is None or abs(datetime.fromisoformat(o["utc"]).timestamp()-f.t)>.001:raise ValueError("exposure mismatch")
        if o.get("position_kind")=="predicted_not_centroid":continue
        xy=np.array([o["solar_x_arcsec"],o["solar_y_arcsec"]],float)
        if not np.isfinite(xy).all():raise ValueError("invalid observation")
        pairs.append((f,xy))
    if len(pairs)<3 or len({f.digest for f,_ in pairs})!=len(pairs):return {"state":"insufficient_observations","report_allowed":False}
    fs=[f for f,_ in pairs]
    if len({f.camera for f in fs})!=1:raise ValueError("mixed instruments")
    epochs=[f.t for f in fs];obs=np.array([x for _,x in pairs])
    results=[]
    try:
        soho=fs[0].camera in ("c2","c3")
        if soho:
            sun,sun_receipt=vectors(10,-21,epochs,correction="LT+S")
            observers=np.array([-ROT@v for v in sun])
        else:
            rr=observer_rows(fs);observers=np.array([rr[f.digest][0] for f in fs])
            sun_receipt=[rr[f.digest][1] for f in fs]
    except Exception as e:return {"state":"unavailable","reason":str(e)[:200],"report_allowed":False}
    for target in targets:
        try:
            if soho:
                vec,receipt=vectors(target,-21,epochs,correction="LT+S")
                predicted=np.array([project(o,ROT@v) for o,v in zip(observers,vec)])
                receipts=[receipt]
            else:
                v,r1=vectors(target,10,epochs)
                v=v@ROT.T
                emit=np.asarray(epochs)-np.linalg.norm(v-observers,axis=1)/C
                v,r2=vectors(target,10,emit)
                predicted=np.array([project(o,ROT@x-o) for o,x in zip(observers,v)])
                receipts=[r1,r2]
            residual=np.linalg.norm(predicted-obs,axis=1)
            results.append({"target":str(target),"state":"compatible_known_target" if np.max(residual)<=tolerance_arcsec else "not_compatible_with_this_target",
                            "predicted_arcsec":predicted.tolist(),"residual_arcsec":residual.tolist(),"receipts":receipts})
        except Exception as e:results.append({"target":str(target),"state":"unavailable","reason":str(e)[:200]})
    return {"state":"diagnostic","observer_evidence":sun_receipt,"matches":results,"tolerance_arcsec":tolerance_arcsec,
            "scope":"explicit IDs only; no exhaustive known-object clearance; CCOR geometric approximation lacks stellar aberration","report_allowed":False}

def triangulate(o1,xy1,o2,xy2,*,sigma_arcsec=30.):
    """Closest points on observer-dependent rays, with a conditioning warning."""
    o1,o2=np.asarray(o1,float),np.asarray(o2,float);d1,d2=ray(o1,xy1),ray(o2,xy2)
    baseline=float(np.linalg.norm(o2-o1))
    if baseline<100000:return {"state":"baseline_too_short","baseline_km":baseline}
    A=np.column_stack((d1,-d2));sv=np.linalg.svd(A,compute_uv=False)
    if sv[-1]<1e-7:return {"state":"degenerate"}
    q=np.linalg.lstsq(A,o2-o1,rcond=None)[0]
    if np.any(q<=0):return {"state":"behind_observer"}
    a=o1+q[0]*d1;b=o2+q[1]*d2;x=(a+b)/2
    # First-order worst-direction conditioning proxy, NOT calibrated CI.
    uncertainty=float(np.hypot(*q)*sigma_arcsec/ARC/sv[-1])
    return {"state":"geometric_diagnostic","position_hci_km":x.tolist(),"separation_km":float(np.linalg.norm(a-b)),
            "radial_distance_rsun":float(np.linalg.norm(x)/RSUN),"conditioning_proxy_km":uncertainty,
            "ranges_km":q.tolist(),"baseline_km":baseline,"ray_angle_deg":math.degrees(math.acos(np.clip(d1@d2,-1,1)))}

def same_soho_association(frames_a,track_a,frames_b,track_b,*,tolerance_arcsec=60.):
    """Compare angular trajectories over actual common time support (no stereo depth)."""
    def extract(fs,tr):
        by={f.digest:f for f in fs};rows=[];seen=set()
        for o in tr["observations"]:
            if o.get("position_kind")=="predicted_not_centroid":continue
            f=by.get(o["sha256"])
            if f is None or f.digest in seen or abs(datetime.fromisoformat(o["utc"]).timestamp()-f.t)>.001:
                raise ValueError("invalid observation identity")
            seen.add(f.digest);rows.append([f.t,o["solar_x_arcsec"],o["solar_y_arcsec"]])
        return np.array(sorted(rows),float)
    a,b=extract(frames_a,track_a),extract(frames_b,track_b)
    if len(a)<3 or len(b)<3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"state":"inconclusive","reason":"insufficient_measured_peaks","report_allowed":False}
    lo=max(a[0,0],b[0,0]);hi=min(a[-1,0],b[-1,0])
    if hi-lo<600:return {"state":"inconclusive","reason":"no_sufficient_overlap","report_allowed":False}
    grid=np.linspace(lo,hi,5)
    def fit(x):
        t=(x[:,0]-lo)/3600
        d=np.column_stack((np.ones(len(t)),t))
        coef=np.linalg.lstsq(d,x[:,1:],rcond=None)[0]
        pred=np.column_stack((np.ones(len(grid)),(grid-lo)/3600))@coef
        rms=float(np.sqrt(np.mean(np.sum((x[:,1:]-d@coef)**2,axis=1))))
        return pred,rms
    x,ra=fit(a);y,rb=fit(b);dist=np.linalg.norm(x-y,axis=1)
    ok=max(ra,rb,float(np.max(dist)))<=tolerance_arcsec
    return {"state":"angularly_compatible_unverified" if ok else "inconclusive","mode":"same_SOHO_angular",
            "overlap_seconds":hi-lo,"comparison_times_unix":grid.tolist(),"differences_arcsec":dist.tolist(),
            "individual_fit_rms_arcsec":[ra,rb],"tolerance_arcsec":tolerance_arcsec,
            "scope":"shared observer angular compatibility only; no depth or calibrated plate registration","report_allowed":False}

def associate(frames_a,track_a,frames_b,track_b,*,sigma_arcsec=30.,max_emission_delta_s=90.):
    """Pair near-simultaneous measured peaks from different instruments.

    Light-time synchronization uses distance to Sun as a first approximation.
    Requires at least three distinct pairs, never declares a common comet.
    """
    if not frames_a or not frames_b or frames_a[0].camera==frames_b[0].camera:raise ValueError("different instruments required")
    if not 0<sigma_arcsec<=300 or not 0<max_emission_delta_s<=300:raise ValueError("invalid geometry limits")
    if {frames_a[0].camera,frames_b[0].camera}=={"c2","c3"}:
        return same_soho_association(frames_a,track_a,frames_b,track_b,tolerance_arcsec=max(60.,2*sigma_arcsec))
    try:
        ra=observer_rows(frames_a);rb=observer_rows(frames_b)
    except Exception as e:return {"state":"unavailable","reason":str(e)[:200],"report_allowed":False}
    def data(fs,tr,r):
        by={f.digest:f for f in fs};out=[];seen=set()
        for v in tr["observations"]:
            if v.get("position_kind")=="predicted_not_centroid":continue
            f=by[v["sha256"]]
            if f.digest in seen or abs(datetime.fromisoformat(v["utc"]).timestamp()-f.t)>.001:raise ValueError("invalid observation identity")
            seen.add(f.digest);o,receipt=r[f.digest]
            out.append((f.t-np.linalg.norm(o)/C,f,o,[v["solar_x_arcsec"],v["solar_y_arcsec"]],receipt))
        return out
    a=data(frames_a,track_a,ra);b=data(frames_b,track_b,rb)
    links=sorted((abs(x[0]-y[0]),i,j) for i,x in enumerate(a) for j,y in enumerate(b) if abs(x[0]-y[0])<=max_emission_delta_s)
    useda=set();usedb=set();pairs=[]
    for dt,i,j in links:
        if i in useda or j in usedb:continue
        useda.add(i);usedb.add(j)
        x,y=a[i],b[j]
        g=triangulate(x[2],x[3],y[2],y[3],sigma_arcsec=sigma_arcsec)
        pairs.append(dict(g,emission_delta_s=dt,mean_approx_emission_unix=(x[0]+y[0])/2,
                          frames=[x[1].digest,y[1].digest],observer_evidence=[x[4],y[4]]))
    good=[v for v in pairs if v["state"]=="geometric_diagnostic" and v["conditioning_proxy_km"]<=10*RSUN and v["separation_km"]<=2*RSUN and v["radial_distance_rsun"]<=50]
    fit=None
    if len(good)>=3:
        tt=np.array([v["mean_approx_emission_unix"] for v in good])
        if np.ptp(tt)>=600:
            pos=np.array([v["position_hci_km"] for v in good])
            A=np.column_stack((np.ones(len(tt)),tt-np.mean(tt)))
            coef=np.linalg.lstsq(A,pos,rcond=None)[0]
            res=np.linalg.norm(pos-A@coef,axis=1)
            fit={"speed_km_s":float(np.linalg.norm(coef[1])),"rms_km":float(np.sqrt(np.mean(res**2))),
                 "residuals_km":res.tolist(),"span_seconds":float(np.ptp(tt))}
    compatible=fit is not None and fit["speed_km_s"]<=1000 and fit["rms_km"]<=2*RSUN
    return {"state":"geometrically_compatible_unverified" if compatible else "inconclusive","pairs":pairs,"usable_geometry_pairs":len(good),"local_motion_fit":fit,
            "scope":"approximate near-simultaneous geometric association; no orbit fit or calibrated covariance","report_allowed":False}


# J2000 mean obliquity; this approximation does not include annual aberration.
OBLIQUITY=math.radians(23.4392911)
EQU=np.array([[1.,0.,0.],[0.,math.cos(OBLIQUITY),-math.sin(OBLIQUITY)],[0.,math.sin(OBLIQUITY),math.cos(OBLIQUITY)]])

def star_catalog_check(frames,observations,*,tolerance_arcsec=60.):
    """Bright Gaia DR3/SIMBAD positive-evidence search, not star-field clearance.

    Query the first measured direction; test the SAME catalogued source
    over all measured epochs. Approximate J2000 axes, proper motion for Gaia,
    and an explicit angular tolerance; missing parallax/aberration and the
    bounded initial cone can miss sources. No automatic rejection.
    """
    from .data import scientific_lookup as sl
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if not 0<tolerance_arcsec<=60:raise ValueError("star tolerance must be <=60 arcsec")
    by={f.digest:f for f in frames}
    actual=[]
    try:
        for o in observations:
            f=by[o["sha256"]]
            if abs(datetime.fromisoformat(o["utc"]).timestamp()-f.t)>.001:raise ValueError("exposure mismatch")
            if o.get("position_kind")=="predicted_not_centroid":continue
            actual.append((f,[o["solar_x_arcsec"],o["solar_y_arcsec"]]))
        if len(actual)<3 or len({f.digest for f,x in actual})!=len(actual):raise ValueError("insufficient distinct measured peaks")
        fs=[f for f,x in actual];obs=observer_rows(fs)
        directions=np.array([EQU@ROT.T@ray(obs[f.digest][0],x) for f,x in actual])
        first=directions[0]
        ra=math.degrees(math.atan2(first[1],first[0]))%360;dec=math.degrees(math.asin(np.clip(first[2],-1,1)))
    except Exception as e:return {"state":"unavailable","reason":str(e)[:200],"report_allowed":False}
    fields="source_id,ra,dec,pmra,pmdec,phot_g_mean_mag"
    query=sl.adql(ra,dec,60,"gaiadr3.gaia_source",fields,"ra","dec")+" AND phot_g_mean_mag<12 ORDER BY phot_g_mean_mag"
    g=sl.tap(sl.GAIA,query,"gaia_dr3",required=tuple(fields.split(",")),cone=(ra,dec,60,"ra","dec","source_id"))
    receipts=[g]
    if not sl.usable_catalog(g):
        query=sl.adql(ra,dec,60,"gaia_dr3_source",fields,"ra","dec")+" AND phot_g_mean_mag<12 ORDER BY phot_g_mean_mag"
        g=sl.tap(sl.IRSA_GAIA,query,"irsa_gaia_dr3",required=tuple(fields.split(",")),cone=(ra,dec,60,"ra","dec","source_id"))
        receipts.append(g)
    query=sl.adql(ra,dec,60,"basic","main_id,ra,dec,pmra,pmdec","ra","dec")
    sim=sl.tap(sl.SIMBAD,query,"simbad",required=("main_id","ra","dec"),cone=(ra,dec,60,"ra","dec","main_id"))
    receipts.append(sim)
    if not sl.usable_catalog(sim) and sim.get("state")!="rate_limited":
        sim=sl.tap(sl.SIMBAD_MIRROR,query,"simbad_mirror",required=("main_id","ra","dec"),cone=(ra,dec,60,"ra","dec","main_id"))
        receipts.append(sim)
    matches=[]
    for r,idcol,epoch in ((g,"source_id",2016.),(sim,"main_id",2000.)):
        for item in r.get("results",[]):
            try:
                a,d=np.deg2rad([float(item["ra"]),float(item["dec"])])
                v=np.array([np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)])
                ea=np.array([-np.sin(a),np.cos(a),0.]);ed=np.array([-np.sin(d)*np.cos(a),-np.sin(d)*np.sin(a),np.cos(d)])
                pmra,pmdec=float(item["pmra"]),float(item["pmdec"])
                if not np.isfinite([pmra,pmdec]).all():continue
                yrs=np.asarray(Time([f.t for f in fs],format="unix").jyear)-epoch
                p=v+yrs[:,None]*(pmra*ea+pmdec*ed)/(1000*ARC)
                p/=np.linalg.norm(p,axis=1)[:,None]
                err=np.arctan2(np.linalg.norm(np.cross(p,directions),axis=1),np.sum(p*directions,axis=1))*ARC
                if np.max(err)<=tolerance_arcsec:
                    matches.append({"provider":r["provider"],"id":str(item[idcol]),"residual_arcsec":err.tolist(),"state":"compatible_catalog_source"})
            except (KeyError,TypeError,ValueError):continue
    usable=[r for r in (g,sim) if sl.usable_catalog(r)]
    state="diagnostic" if len(usable)==2 else "partial_catalog_check" if usable else "unavailable"
    return {"state":state,"matches":matches,"query_center_icrs_deg":[ra,dec],"receipts":receipts,
            "scope":"bounded bright Gaia/SIMBAD cone; approximate direction/PM, no completeness, no catalogue clearance","report_allowed":False}
