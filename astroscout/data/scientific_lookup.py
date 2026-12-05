"""Read-only, credential-optional scientific evidence acquisition.

Known provider adapters, not an unrestricted browser. No login or CAPTCHA
bypass, no external report submission. Unknown evidence stays unknown.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urlsplit
import requests
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io.votable import parse
from .tns import cone_search
from .tns_snapshot import snapshot_lookup

TNS_WEB="https://www.wis-tns.org/search"
GAIA="https://gea.esac.esa.int/tap-server/tap/sync"
IRSA_GAIA="https://irsa.ipac.caltech.edu/TAP/sync"
HEASARC_VSX="https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"
VIZIER="https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
SIMBAD="https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
SIMBAD_MIRROR="https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
SKYBOT="https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
NED="https://ned.ipac.caltech.edu/tap/sync"
PS1="https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"

def now():
    return datetime.now(timezone.utc).isoformat()

def validate(ra,dec,radius):
    if not all(math.isfinite(x) for x in (ra,dec,radius)) or not (0<=ra<360 and -90<=dec<=90 and 0<radius<=60):
        raise ValueError("invalid cone")

def stamp(provider,state,**kw):
    return {"provider":provider,"state":state,"checked_utc":now(),**kw}

def get(url,params,session=requests,allow_no_content=False):
    r=session.get(url,params=params,timeout=(6,20),headers={"User-Agent":"AstroScout/0.6 scientific catalog query"},allow_redirects=False)
    if r.status_code==204 and allow_no_content:
        return r
    if r.status_code==429:
        raise RuntimeError("rate_limited")
    if r.status_code!=200:
        raise RuntimeError("http_"+str(r.status_code))
    if len(r.content)>4*1024*1024:
        raise ValueError("response too large")
    return r

def error(exc):
    return str(exc) if isinstance(exc,RuntimeError) and re.fullmatch(r"http_\d+|rate_limited",str(exc)) else type(exc).__name__

class SearchPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inputs={}
        self.rows=[]
        self.row=None
        self.cell=None
        self.text=[]
        self.names=[]
        self.select=None
        self.units=None
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=="input" and a.get("name"):
            self.inputs[a["name"]]=a.get("value","")
        if tag=="select":self.select=a.get("name")
        if tag=="option" and self.select=="coords_unit" and "selected" in a:self.units=a.get("value")
        if tag=="tr":
            self.row=[]
        if tag in ("td","th") and self.row is not None:
            self.cell=[]
        if tag=="a" and self.row is not None:
            path=urlsplit(a.get("href","")).path
            m=re.fullmatch(r"/object/(\d{4}[a-z]+)",path)
            if m:self.names.append(m[1])
    def handle_data(self,data):
        self.text.append(data)
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag=="select":self.select=None
        if tag in ("td","th") and self.cell is not None and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell=None
        if tag=="tr" and self.row is not None:
            self.rows.append(self.row)
            self.row=None

def parse_tns_page(html,ra,dec,radius):
    """Require echoed cone and explicit result evidence, never infer from blank HTML."""
    p=SearchPage()
    p.feed(html)
    text=" ".join(" ".join(p.text).split()).lower()
    if "captcha" in text or "access denied" in text or "verify you are human" in text:
        raise ValueError("blocked page")
    target=SkyCoord(ra*u.deg,dec*u.deg)
    try:
        a,b=p.inputs["ra"],p.inputs["decl"]
        if ":" in a or " " in a.strip():
            echoed=SkyCoord(a,b,unit=(u.hourangle,u.deg))
        else:
            echoed=SkyCoord(float(a)*u.deg,float(b)*u.deg)
        if target.separation(echoed).arcsec>.1 or abs(float(p.inputs["radius"])-radius)>.001:
            raise ValueError("cone not echoed")
    except (KeyError,ValueError,TypeError):
        raise ValueError("unverified search form")
    if p.units!="arcsec" and p.inputs.get("coords_unit")!="arcsec":
        raise ValueError("unverified cone units")
    cols=None
    matches=[]
    for row in p.rows:
        normalized=[v.lower().strip() for v in row]
        if "ra" in normalized and "dec" in normalized and "name" in normalized:
            cols=[normalized.index(k) for k in ("name","ra","dec")]
            continue
        if cols is None or len(row)<=max(cols):continue
        name,a,b=(row[i] for i in cols)
        m=re.search(r"\b\d{4}[a-z]+\b",name)
        if not m:continue
        try:
            pos=SkyCoord(a,b,unit=(u.hourangle,u.deg)) if ":" in a or " " in a.strip() else SkyCoord(float(a)*u.deg,float(b)*u.deg)
            sep=float(target.separation(pos).arcsec)
        except (ValueError,TypeError):
            continue
        if sep<=radius+.15:
            matches.append({"designation":m[0],"separation_arcsec":sep,"url":"https://www.wis-tns.org/object/"+m[0]})
    if matches:return "match",matches
    if "no results found" in text and not p.names and (p.units=="arcsec" or p.inputs.get("coords_unit")=="arcsec"):
        return "no_match",[]
    raise ValueError("unverified result table")

def tns_web(ra,dec,radius=10,*,session=requests):
    validate(ra,dec,radius)
    coord=SkyCoord(ra*u.deg,dec*u.deg)
    params={"ra":coord.ra.to_string(unit=u.hourangle,sep=":",precision=3,pad=True),
            "decl":coord.dec.to_string(unit=u.deg,sep=":",precision=2,pad=True,alwayssign=True),
            "radius":str(radius),"coords_unit":"arcsec","num_page":50,"public":"all","isTNS_AT":"all"}
    try:
        r=get(TNS_WEB,params,session)
        state,rows=parse_tns_page(r.text,ra,dec,radius)
        return stamp("tns_public_web",state,radius_arcsec=radius,results=rows,
                     query_ra_deg=ra,query_dec_deg=dec,
                     scope="public visible search results",source_url=r.url,
                     sha256=hashlib.sha256(r.content).hexdigest())
    except Exception as e:
        return stamp("tns_public_web","unavailable",error=error(e),source_url=TNS_WEB)

def tns_lookup(ra,dec,radius=10,*,mirror_state="unavailable",session=requests,api=cone_search,snapshot=snapshot_lookup):
    validate(ra,dec,radius)
    a=api(ra,dec,radius)
    attempts=[stamp("tns_authenticated",a["state"],**{k:v for k,v in a.items() if k!="state"})]
    if a["state"] in ("match","no_match"):
        if a["state"]=="no_match" and mirror_state=="match":
            attempts.append(stamp("broker_mirror","match"))
            return {"state":"mirror_match","authority":"conflicting_evidence","attempts":attempts}
        return {"state":a["state"],"authority":"official_api","attempts":attempts}
    staged=None
    if a["state"]!="rate_limited":
        staged=snapshot(ra,dec,radius)
        attempts.append(staged)
        if staged["state"]=="match":
            return {"state":"match","authority":"official_staged_csv","attempts":attempts}
        w=tns_web(ra,dec,radius,session=session)
        attempts.append(w)
        if w["state"] in ("match","no_match"):
            if w["state"]=="no_match" and mirror_state=="match":
                attempts.append(stamp("broker_mirror","match"))
                return {"state":"mirror_match","authority":"conflicting_evidence","attempts":attempts}
            return {"state":w["state"],"authority":"official_public_web","attempts":attempts}
    attempts.append(stamp("broker_mirror",mirror_state))
    if mirror_state=="match":
        return {"state":"mirror_match","authority":"mirror_only","attempts":attempts}
    if staged and staged["state"]=="snapshot_no_match_only":
        return {"state":"snapshot_no_match_only","authority":"official_staged_csv","coverage_through_utc":staged["coverage_through_utc"],"attempts":attempts}
    return {"state":"mirror_match" if mirror_state=="match" else "mirror_no_match_only" if mirror_state=="mirror_no_match_only" else "unverified","authority":"mirror_only" if mirror_state in ("match","mirror_no_match_only") else "none","attempts":attempts}

def tap(endpoint,query,provider,*,session=requests,required=(),cone=None):
    try:
        r=get(endpoint,{"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"votable","QUERY":query},session)
        v=parse(io.BytesIO(r.content))
        infos=list(v.infos)
        for resource in v.resources:
            infos.extend(resource.infos)
            for table in resource.tables:infos.extend(table.infos)
        states=[str(i.value).upper() for i in infos if str(i.name).upper()=="QUERY_STATUS"]
        if "OK" not in states or any(s not in ("OK",) for s in states):
            raise ValueError("TAP unsuccessful or overflow")
        table=v.get_first_table().to_table(use_names_over_ids=True)
        if not set(required)<=set(table.colnames):
            raise ValueError("unexpected catalogue schema")
        rows=[]
        for row in table:
            item={}
            for name in table.colnames:
                value=row[name]
                if getattr(value,"mask",False):item[name]=None
                elif isinstance(value,bytes):item[name]=value.decode("utf-8","replace")
                elif hasattr(value,"item"):item[name]=value.item()
                else:item[name]=value
                if isinstance(item[name],float) and not math.isfinite(item[name]):item[name]=None
            if cone:
                ra,dec,radius,racol,deccol,idcol=cone
                x,y=float(item[racol]),float(item[deccol])
                validate(x,y,radius)
                identity=item.get(idcol)
                if not isinstance(identity,(str,int)) or isinstance(identity,bool) or not str(identity).strip():
                    raise ValueError("missing exact catalogue identifier")
                distance=float(SkyCoord(ra*u.deg,dec*u.deg).separation(SkyCoord(x*u.deg,y*u.deg)).arcsec)
                if distance>radius+.01:
                    raise ValueError("catalogue response outside query cone")
                item["separation_arcsec"]=distance
            rows.append(item)
        return stamp(provider,"match" if rows else "no_match",results=rows,
                     source_url=endpoint,query=query,sha256=hashlib.sha256(r.content).hexdigest(),
                     truncated=len(rows)>=50)
    except Exception as e:
        code=error(e)
        state="rate_limited" if code=="rate_limited" else "permission_required" if code in ("http_401","http_403") else "unavailable"
        return stamp(provider,state,error=code,source_url=endpoint)

def adql(ra,dec,radius,table,columns,racol,deccol):
    validate(ra,dec,radius)
    return (f"SELECT TOP 50 {columns} FROM {table} WHERE 1=CONTAINS("
            f"POINT('ICRS',{racol},{deccol}),CIRCLE('ICRS',{ra:.9f},{dec:.9f},{radius/3600:.12f}))")

def skybot(ra,dec,epoch_jd,observer,radius=30,*,session=requests):
    validate(ra,dec,radius)
    if not math.isfinite(epoch_jd) or not 2411320<=epoch_jd<=2473540:
        raise ValueError("invalid epoch JD")
    if not re.fullmatch(r"[A-Za-z0-9]{3}",observer):
        raise ValueError("observer MPC code required")
    params={"-ep":epoch_jd,"-ra":ra,"-dec":dec,"-rs":radius,"-observer":observer,
            "-mime":"json","-output":"basic","-filter":0,"-from":"AstroScout"}
    try:
        r=get(SKYBOT,params,session,allow_no_content=True)
        rows=[] if r.status_code==204 else r.json()
        if not isinstance(rows,list) or any(not isinstance(x,dict) or not x.get("Name") for x in rows):
            raise ValueError("unexpected SkyBoT response")
        return stamp("skybot","nearby_objects" if rows else "no_match",results=rows,
                     epoch_jd=epoch_jd,observer=observer,radius_arcsec=radius,source_url=SKYBOT,
                     sha256=hashlib.sha256(r.content).hexdigest())
    except Exception as e:
        return stamp("skybot","unavailable",error=error(e),epoch_jd=epoch_jd,observer=observer)

def panstarrs(ra,dec,radius,*,session=requests):
    validate(ra,dec,radius)
    if dec < -30:
        return stamp("panstarrs_dr2","outside_nominal_coverage")
    try:
        r=get(PS1,{"ra":ra,"dec":dec,"radius":radius/3600,"pagesize":50,
                   "columns":"[objID,raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag]"},session)
        reader=csv.DictReader(io.StringIO(r.text))
        if not {"objID","raMean","decMean"}.issubset(reader.fieldnames or []):
            raise ValueError("unverified catalog schema")
        rows=list(reader)
        return stamp("panstarrs_dr2","match" if rows else "no_match",results=rows,
                     source_url=PS1,truncated=len(rows)>=50,sha256=hashlib.sha256(r.content).hexdigest())
    except Exception as e:
        return stamp("panstarrs_dr2","unavailable",error=error(e))

def usable_catalog(attempt):
    return attempt.get("state") in ("match","no_match") and not attempt.get("truncated")

def milliquas_snapshot_negative(a):
    return (a.get("state")=="snapshot_no_match_only" and a.get("release")=="Milliquas v8 (2023)"
            and a.get("coverage_through_utc")=="2023-06-30" and not a.get("truncated")
            and a.get("results")==[] and isinstance(a.get("sha256"),str)
            and re.fullmatch(r"[0-9a-f]{64}",a["sha256"]) is not None)

def catalogue_route(ra,dec,radius,route,session):
    endpoint,table,columns,racol,deccol,idcol,provider=route
    required=tuple(columns.split(",")) if columns!="*" else (racol,deccol,idcol)
    a=tap(endpoint,adql(ra,dec,radius,table,columns,racol,deccol),provider,
               session=session,required=required,cone=(ra,dec,radius,racol,deccol,idcol))
    return dict(a,query_schema="catalogue-cone-v1",query_ra_deg=ra,query_dec_deg=dec,radius_arcsec=radius)

def chain(ra,dec,radius,routes,session,controller=None):
    attempts=[]
    for route in routes:
        result=controller.call(route[-1],lambda:catalogue_route(ra,dec,radius,route,session)) if controller else catalogue_route(ra,dec,radius,route,session)
        attempts.append(result)
        if usable_catalog(result):break
    return attempts

def catalogs(ra,dec,radius=5,*,session=requests,extended=False,controller=None):
    # Extended remote destinations are opt-in at the public-survey caller.
    # The private XMO path deliberately uses the original destination set.
    validate(ra,dec,radius)
    fields="source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag"
    gaia=[(GAIA,"gaiadr3.gaia_source",fields,"ra","dec","source_id","gaia_dr3")]
    if extended:
        gaia.append((IRSA_GAIA,"gaia_dr3_source",fields,"ra","dec","source_id","irsa_gaia_dr3"))
    gaia.append((VIZIER,'"I/355/gaiadr3"',"*","RA_ICRS","DE_ICRS","Source","vizier_gaia_dr3"))
    if controller:gaia=controller.order("Gaia",gaia,lambda r:r[-1])
    out={"gaia":chain(ra,dec,radius,gaia,session,controller)}
    q=adql(ra,dec,radius,"basic","main_id,ra,dec,otype","ra","dec")
    routes=[(SIMBAD,"simbad"),(SIMBAD_MIRROR,"simbad_mirror")]
    if controller:routes=controller.order("SIMBAD",routes,lambda r:r[-1])
    out["simbad"]=[]
    for endpoint,name in routes:
        f=lambda:tap(endpoint,q,name,session=session)
        result=controller.call(name,f) if controller else f()
        out["simbad"].append(result)
        if usable_catalog(result):break
    vsx=[(VIZIER,'"B/vsx/vsx"',"*","RAJ2000","DEJ2000","Name","vizier_vsx")]
    if extended:
        vsx.append((HEASARC_VSX,"aavsovsx","name,ra,dec,period","ra","dec","name","heasarc_vsx"))
    out["vsx"]=chain(ra,dec,radius,vsx,session)
    out["ned"]=[tap(NED,adql(ra,dec,radius,"objdir","ra,dec","ra","dec"),"ned_objdir",session=session)]
    out["panstarrs"]=[panstarrs(ra,dec,radius,session=session)]
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ra",type=float,required=True)
    p.add_argument("--dec",type=float,required=True)
    p.add_argument("--radius",type=float,default=10)
    p.add_argument("--epoch-jd",type=float)
    p.add_argument("--observer",help="MPC observatory code for epoch-specific SkyBoT lookup")
    p.add_argument("--output",required=True)
    a=p.parse_args(argv)
    if (a.epoch_jd is None)!=(a.observer is None):p.error("provide epoch and observer together")
    result={"tns":tns_lookup(a.ra,a.dec,a.radius),"catalogs":catalogs(a.ra,a.dec,min(a.radius,5))}
    if a.epoch_jd is not None:result["skybot"]=skybot(a.ra,a.dec,a.epoch_jd,a.observer)
    from pathlib import Path
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print("TNS",result["tns"]["state"],"catalogs",{k:[r["state"] for r in v] for k,v in result["catalogs"].items()})
    return 0 if result["tns"]["state"] in ("match","no_match") else 2

if __name__=="__main__":
    raise SystemExit(main())
