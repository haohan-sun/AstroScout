"""ATO route control using only completed, timestamped public provider attempts."""
from .ato_v2 import AdaptiveRouter
from .ato import ROUTES
import time
from .data.scientific_lookup import usable_catalog

ALIASES={"gaia_dr3":"Gaia","vizier_gaia_dr3":"Gaia_VizieR",
         "simbad":"SIMBAD","simbad_mirror":"SIMBAD_mirror"}
class Controller:
    def __init__(self,db,cycle):
        self.db=db;self.cycle=cycle
        db.execute("""CREATE TABLE IF NOT EXISTS integration_routes(
          id INTEGER PRIMARY KEY,cycle INTEGER NOT NULL,route TEXT NOT NULL,
          state TEXT NOT NULL,usable INTEGER NOT NULL,seconds REAL NOT NULL,censored INTEGER NOT NULL)""")
        self.router=AdaptiveRouter({r:[] for r in ALIASES.values()},mode="ato")
        self.counts={r:0 for r in ALIASES.values()}
        for r,ok,seconds,tick,censored in db.execute("SELECT route,usable,seconds,cycle,censored FROM integration_routes ORDER BY id"):
            self.router.observe(r,bool(ok),seconds,tick,censored=bool(censored))
            if not censored:self.counts[r]+=1
    def order(self,group,items,provider):
        # Do not perturb sparse-history routes. Retain the entire original
        # route set, including additional providers not in the original ATO.
        names=ROUTES[group]
        if any(self.counts.get(r,0)<3 for r in names):return list(items)
        ranked=self.router.ranked(group)
        probe=self.router.probe_route([group],self.cycle)
        if probe in ranked:ranked=[probe]+[r for r in ranked if r!=probe]
        out=list(items);indices=[i for i,x in enumerate(out) if ALIASES.get(provider(x)) in ranked]
        ordered=sorted([out[i] for i in indices],key=lambda x:ranked.index(ALIASES[provider(x)]))
        for i,x in zip(indices,ordered):out[i]=x
        return out
    def call(self,provider,fn):
        route=ALIASES.get(provider)
        if route is None:return fn()
        start=time.monotonic()
        try:r=fn()
        except Exception:
            self.observe(route,"exception",False,time.monotonic()-start,True)
            raise
        state=str(r.get("state","unknown"))
        censored=state not in ("match","no_match","unavailable","incomplete") or bool(r.get("truncated"))
        self.observe(route,state,usable_catalog(r),time.monotonic()-start,censored)
        return r
    def observe(self,route,state,ok,seconds,censored):
        seconds=max(.001,seconds)
        with self.db:self.db.execute("INSERT INTO integration_routes(cycle,route,state,usable,seconds,censored) VALUES(?,?,?,?,?,?)",
                                    (self.cycle,route,state,int(ok),seconds,int(censored)))
        self.router.observe(route,ok,seconds,self.cycle,censored=censored)
        if not censored:self.counts[route]+=1
