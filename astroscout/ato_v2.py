"""Censored-outcome learning and endpoint-specific routing; no future inputs."""
from astroscout.ato import Router, ROUTES, CONTEXT
import random
class AdaptiveRouter(Router):
    def __init__(self, profile, mode='ato', gamma=.9, probe_period=12, seed=0):
        super().__init__(profile,gamma=gamma,probe_period=probe_period or 12)
        self.mode=mode;self.probes_enabled=bool(probe_period) and mode in ('ato','routing');self.rng=random.Random(seed)
        if mode=='static':
            for r,rows in profile.items():
                b=self.beliefs[r];ok=sum(x['state'] in {'match','no_match','nearby_objects','outside_nominal_coverage'} and x.get('error') is None for x in rows)
                b.alpha=1+ok;b.beta=1+len(rows)-ok;b.latency=sum(float(x['seconds']) for x in rows)/len(rows)
    def observe(self,route,ok,seconds,tick,*,censored=False):
        if censored or self.mode in ('fixed','required','static'):return
        b=self.beliefs[route]
        b.alpha=self.gamma*b.alpha+int(ok);b.beta=self.gamma*b.beta+int(not ok)
        # Isolate reliability discount from latency tracking in the ablation.
        b.latency=.9*b.latency+.1*seconds;b.last_round=tick
    def ranked(self,group):
        if self.mode in ('fixed','required'):return [r for r in ROUTES[group] if r in self.beliefs]
        return super().ranked(group)
    def choose(self,group):
        if self.mode!='ts':return self.ranked(group)
        routes=self.ranked(group);scores={r:self.rng.betavariate(self.beliefs[r].alpha,self.beliefs[r].beta)/max(self.beliefs[r].latency,self.epsilon) for r in routes}
        return sorted(routes,key=lambda r:-scores[r])
    def probe_route(self,groups,tick):return super().probe_route(groups,tick) if self.probes_enabled else None
