"""Bounded discovery of public Xingming / China-VO FITS resources.

No API is required: the crawler follows public HTML links on verified hosts.
It does not bypass authentication, robots rules, rate limits or CAPTCHAs.
The inventory is not a detection result. Downloading is opt-in.
"""
from __future__ import annotations
import argparse
from collections import deque
from calendar import monthrange
from datetime import date, timedelta
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit, urlunsplit, unquote
from urllib.robotparser import RobotFileParser
import requests

OFFICIAL = "https://xjltp.china-vo.org/cylj.html"
HOSTS = {"xjltp.china-vo.org","nadc.china-vo.org","download.china-vo.org","psp.china-vo.org"}
ROOTS = {
    "PSP": ("https://nadc.china-vo.org/psp/pspdata/",),
    "NEXT": ("https://nadc.china-vo.org/psp/next/",),
    "HMT": ("https://nadc.china-vo.org/psp/hmt/",
            "https://download.china-vo.org/psp/hmt/PSP-HMT-DATA/data/"),
    "CSP": ("https://nadc.china-vo.org/psp/csp/",),
    "PAT": ("https://nadc.china-vo.org/psp/pat/",),
    "EAST": ("https://nadc.china-vo.org/psp/east/",),
    "KATS": (),
}
AGENT = "AstroScout-PublicArchive/0.6"
FITS = re.compile(r"\.(?:fits?|fts)(?:\.(?:gz|fz))?$|\.fz$", re.I)
DATE = re.compile(r"(?<!\d)(20\d{2})[-_/]?(\d{2})[-_/]?(\d{2})(?!\d)")

def allowed(url):
    try:
        u=urlsplit(url)
        path=unquote(u.path)
        return (u.scheme=="https" and u.hostname in HOSTS and not u.username and not u.password
                and u.port in (None,443) and not u.query
                and not any(p in {".",".."} for p in path.split("/")) and "\\" not in path
                and (path.startswith("/psp/") or
                     (u.hostname=="xjltp.china-vo.org" and path=="/cylj.html")))
    except ValueError:
        return False

def clean(base,href):
    try:
        u=urlsplit(urljoin(base,href))
        if u.scheme=="http" and u.hostname in HOSTS:
            u=u._replace(scheme="https")
        url=urlunsplit(u._replace(fragment=""))
        return url if allowed(url) else None
    except ValueError:
        return None

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            href=dict(attrs).get("href")
            if href:self.hrefs.append(href)

def links(base,html):
    parser=Links()
    parser.feed(html)
    return sorted({u for href in parser.hrefs if (u:=clean(base,href)) and u!=base})

def dates(url):
    found=[]
    for y,m,d in DATE.findall(unquote(urlsplit(url).path)):
        try:found.append(date(int(y),int(m),int(d)))
        except ValueError:pass
    return found

def time_hint(url):
    """Use exact date hints first, then dated directory years/months."""
    exact=dates(url)
    if exact:
        return max(exact)
    parts=unquote(urlsplit(url).path).split("/")
    hints=[]
    for i,part in enumerate(parts):
        m=re.fullmatch(r"(20\d{2})(?:[-_]?([01]\d)|HMT)?",part,re.I)
        if not m:
            continue
        y=int(m.group(1))
        mo=int(m.group(2)) if m.group(2) else 12
        if not m.group(2) and i+1<len(parts) and re.fullmatch(r"0?[1-9]|1[0-2]",parts[i+1]):
            mo=int(parts[i+1])
        if 1<=mo<=12:
            hints.append(date(y,mo,monthrange(y,mo)[1]))
    return max(hints,default=None)

def recent(url,cutoff):
    d=time_hint(url)
    return d is None or d>=cutoff

def auxiliary(url):
    parts=unquote(urlsplit(url).path).lower().split("/")
    return any(t in {"plan","calibration","calibrate-psp","solvedtxt","flat","flats","bias","dark","darks","temp"} for t in parts)

def crawl_priority(url):
    p=unquote(urlsplit(url).path).lower()
    science="/psp-hmt-data/data/" in p or "/data/" in p
    return (not auxiliary(url),science,time_hint(url) or date.min,url)

class PublicWeb:
    def __init__(self):
        self.robots={}
        self.session=requests.Session()
        self.session.headers["User-Agent"]=AGENT
        self.last={}
    def _get(self,url,**kwargs):
        host=urlsplit(url).hostname
        wait=max(0,1.0-(time.monotonic()-self.last.get(host,0)))
        if wait:time.sleep(wait)
        self.last[host]=time.monotonic()
        return self.session.get(url,timeout=(8,20),allow_redirects=False,**kwargs)
    def permitted(self,url):
        u=urlsplit(url)
        root=f"{u.scheme}://{u.netloc}"
        if root not in self.robots:
            try:
                with self._get(root+"/robots.txt",stream=True) as resp:
                    if resp.status_code==404:
                        self.robots[root]=True
                    elif resp.status_code==200:
                        data=b""
                        for chunk in resp.iter_content(8192):
                            data+=chunk
                            if len(data)>512000:raise ValueError("robots too large")
                        rp=RobotFileParser()
                        rp.parse(data.decode("utf-8",errors="replace").splitlines())
                        self.robots[root]=rp
                    else:self.robots[root]=False
            except (requests.RequestException,ValueError):
                self.robots[root]=False
        rule=self.robots[root]
        return rule if isinstance(rule,bool) else rule.can_fetch(AGENT,url)
    def get(self,url,cap):
        for _ in range(4):
            if not allowed(url) or not self.permitted(url):
                raise PermissionError("URL outside permitted public archive or robots rule")
            with self._get(url,stream=True) as r:
                if r.is_redirect:
                    url=clean(url,r.headers.get("Location",""))
                    if not url:raise PermissionError("redirect outside archive")
                    continue
                r.raise_for_status()
                size=r.headers.get("Content-Length")
                if size and int(size)>cap:raise ValueError("resource exceeds byte budget")
                data=bytearray()
                for chunk in r.iter_content(65536):
                    data.extend(chunk)
                    if len(data)>cap:raise ValueError("resource exceeds byte budget")
                return url,bytes(data),r.headers.get("Content-Type","")
        raise ValueError("too many redirects")
    def page(self,url):
        final,raw,ctype=self.get(url,2*1024*1024)
        if "html" not in ctype.lower() and not raw.lstrip().startswith(b"<"):
            raise ValueError("not an HTML index")
        return final,raw.decode("utf-8",errors="replace")

def discover(projects,days=3,max_pages=24,max_files=200,web=None,today=None):
    if not (1<=days<=365 and 1<=max_pages<=500 and 1<=max_files<=2000):
        raise ValueError("invalid discovery budget")
    web=web or PublicWeb()
    cutoff=(today or date.today())-timedelta(days=days-1)
    sources={p:list(ROOTS[p]) for p in projects}
    observations=[]
    try:
        final,html=web.page(OFFICIAL)
        for u in links(final,html):
            parts=urlsplit(u).path.lower().split("/")
            for p in projects:
                token="pspdata" if p=="PSP" else p.lower()
                if token in parts and not FITS.search(unquote(urlsplit(u).path)) and u not in sources[p]:
                    sources[p].append(u)
        observations.append({"url":OFFICIAL,"state":"ok"})
    except Exception as e:
        observations.append({"url":OFFICIAL,"state":"unavailable","error_type":type(e).__name__})
    queues={p:deque((u,0) for u in sorted(sources[p],key=crawl_priority,reverse=True)) for p in projects}
    files={}
    auxiliary_links=set()
    visited=set()
    fetched=0
    while fetched<max_pages and len(files)<max_files and any(queues.values()):
        for p,q in queues.items():
            if not q or fetched>=max_pages or len(files)>=max_files:continue
            url,depth=q.popleft()
            if url in visited or not recent(url,cutoff):continue
            visited.add(url)
            fetched+=1
            try:
                final,html=web.page(url)
                found=links(final,html)
                observations.append({"project":p,"url":url,"state":"ok","links":len(found)})
                # Newest dated child directories first; unknown dates remain visible.
                found.sort(key=crawl_priority,reverse=True)
                children=[]
                for u in found:
                    if auxiliary(u):
                        if len(auxiliary_links)<max_files:auxiliary_links.add(u)
                        continue
                    if not recent(u,cutoff):continue
                    path=unquote(urlsplit(u).path)
                    if FITS.search(path):
                        if len(files)<max_files:
                            files.setdefault(u,{"project":p,"url":u,
                                "date_hint":max(dates(u)).isoformat() if dates(u) else None})
                    elif depth<7 and u not in visited and urlsplit(u).hostname!="xjltp.china-vo.org" and (path.endswith("/") or path.lower().endswith((".html",".htm"))):
                        # Do not crawl parent directories or unrelated project trees.
                        current=urlsplit(final).path
                        if (urlsplit(u).hostname!=urlsplit(final).hostname or
                            (path.startswith(current.rstrip("/")+"/") and path!=current)):
                            children.append((u,depth+1))
                q.extendleft(reversed(children))
            except Exception as e:
                observations.append({"project":p,"url":url,"state":"unavailable","error_type":type(e).__name__})
    return {"official_index":OFFICIAL,"cutoff_date_hint":cutoff.isoformat(),
            "projects":sources,"requests":observations,
            "files":sorted(files.values(),key=lambda x:(x["date_hint"] or "",x["url"]),reverse=True),
            "auxiliary_links":sorted(auxiliary_links),
            "no_verified_entry":[p for p in projects if not sources[p]],
            "budget_exhausted":any(queues.values()) or len(files)>=max_files,
            "scope":"public HTML link discovery only; date hints are not FITS observation epochs"}

def download(inventory,out,count=3,max_mib=100,web=None):
    web=web or PublicWeb()
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    budget=max_mib*1024*1024
    results=[]
    for entry in inventory["files"][:count]:
        u=entry["url"]
        if budget<=0:break
        try:
            if not allowed(u) or not FITS.search(unquote(urlsplit(u).path)):
                raise ValueError("untrusted FITS link")
            final,raw,ctype=web.get(u,budget)
            if not (raw.startswith(b"SIMPLE  ") or raw.startswith(b"\x1f\x8b")):
                raise ValueError("not recognizable FITS or gzip bytes")
            from astropy.io import fits
            import io
            with fits.open(io.BytesIO(raw),memmap=False,lazy_load_hdus=True) as hdus:
                h=hdus[0].header
                metadata={k:str(h[k]) for k in ("DATE-OBS","OBJECT","FILTER","EXPTIME","IMAGETYP","NAXIS") if k in h}
            sha=hashlib.sha256(raw).hexdigest()
            suffix=".fits.gz" if raw.startswith(b"\x1f\x8b") else ".fits"
            target=out/(sha+suffix)
            if not target.exists():target.write_bytes(raw)
            budget-=len(raw)
            results.append({**entry,"state":"downloaded","final_url":final,"sha256":sha,
                            "bytes":len(raw),"path":str(target),"header":metadata})
        except Exception as e:
            results.append({**entry,"state":"unavailable","error_type":type(e).__name__})
    return results

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projects",nargs="+",choices=ROOTS,default=list(ROOTS))
    p.add_argument("--days",type=int,default=3)
    p.add_argument("--max-pages",type=int,default=24)
    p.add_argument("--max-files",type=int,default=200)
    p.add_argument("--download",type=int,default=0,help="Download at most N identified FITS")
    p.add_argument("--max-mib",type=int,default=100)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    if not 0<=a.download<=100 or not 1<=a.max_mib<=500:
        p.error("invalid download budget")
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        p.error("output must be new or empty")
    a.output.mkdir(parents=True,exist_ok=True)
    result=discover(list(dict.fromkeys(a.projects)),a.days,a.max_pages,a.max_files)
    if a.download:
        result["downloads"]=download(result,a.output/"fits",a.download,a.max_mib)
    (a.output/"inventory.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("FITS links:",len(result["files"]),"pages:",len(result["requests"]),
          "downloaded:",sum(x["state"]=="downloaded" for x in result.get("downloads",[])))
    incomplete=(bool(result["no_verified_entry"]) or result["budget_exhausted"]
                or any(x["state"]!="ok" for x in result["requests"])
                or any(x["state"]!="downloaded" for x in result.get("downloads",[])))
    return 2 if incomplete or not result["files"] else 0
if __name__=="__main__":
    raise SystemExit(main())
