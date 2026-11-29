"""Causal per-campaign route estimates, independent of replay samples and labels."""
from dataclasses import dataclass
ROUTES={'TNS':('TNS',),'Gaia':('Gaia','Gaia_VizieR'),'SIMBAD':('SIMBAD','SIMBAD_mirror'),'NED':('NED',),'Pan-STARRS':('Pan-STARRS',),'SkyBoT':('SkyBoT',)}
CONTEXT=('SIMBAD','NED','Pan-STARRS')
@dataclass
class Belief:
    alpha:float=1.
    beta:float=1.
    latency:float=1.
    last_round:int=-1
    @property
    def p(self):return self.alpha/(self.alpha+self.beta)
    def update(self,success,seconds,tick,gamma=.9):
        self.alpha=gamma*self.alpha+int(success);self.beta=gamma*self.beta+int(not success)
        self.latency=gamma*self.latency+(1-gamma)*seconds;self.last_round=tick
class Router:
    def __init__(self,names,gamma=.9,probe_period=12,epsilon=.01):
        self.beliefs={r:Belief() for r in names};self.gamma=gamma;self.probe_period=probe_period;self.epsilon=epsilon
    def ranked(self,group):
        return sorted((r for r in ROUTES[group] if r in self.beliefs),key=lambda r:-self.beliefs[r].p/max(self.beliefs[r].latency,self.epsilon))
    def update(self,route,success,seconds,tick):self.beliefs[route].update(success,seconds,tick,self.gamma)
    def group_risk(self,group):
        survival=1.;cost=0.
        for r in self.ranked(group):
            b=self.beliefs[r];cost+=survival*max(b.latency,self.epsilon);survival*=1-b.p
        return survival/max(cost,self.epsilon)
    def groups(self,required):return sorted(required,key=lambda g:-self.group_risk(g))
    def probe_route(self,groups,tick):
        if tick==0 or tick%self.probe_period:return None
        choices=[]
        for g in groups:
            routes=self.ranked(g);primary=ROUTES[g][0]
            if len(routes)>1 and primary in routes and routes[0]!=primary and tick-self.beliefs[primary].last_round>=self.probe_period:choices.append(primary)
        return min(choices,key=lambda r:(self.beliefs[r].last_round,r),default=None)
