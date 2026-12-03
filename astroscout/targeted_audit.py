"""Finite-batch false clearance audit. Not population FDR or report authorization.

Each policy fixes its admitted and nonadmitted sets before independent uniform
permutations are drawn. Reuse adjudications only inside declared random prefixes.
"""
from .cohort_audit import Audit,interval,looks
import hashlib,random

class TargetedAudit:
    def __init__(self,rows,policies,seed,alpha=.05):
        checked=Audit(rows,policies,seed,alpha)
        self.rows=checked.rows;self.policies=checked.policies
        self.orders={}
        for j,p in enumerate(self.policies):
            for admitted in (True,False):
                ids=sorted(i for i,d in self.rows.items() if (d[j]==1)==admitted)
                if not ids:continue
                r=random.Random(int.from_bytes(hashlib.sha256(repr((seed,p,admitted)).encode()).digest(),"big"))
                r.shuffle(ids);self.orders[p,admitted]=ids
        self.alpha=alpha/sum(len(looks(len(ids))) for ids in self.orders.values())
        self.labels={};self.pending=None
    def _look(self,ids):
        # No opportunistic use of labels outside a declared prefix.
        n=0
        for i in ids:
            if i not in self.labels:break
            n+=1
        return max((v for v in looks(len(ids)) if v<=n),default=0)
    def risk(self):
        out={}
        for p in self.policies:
            v={"coverage":sum(d[self.policies.index(p)]==1 for d in self.rows.values())/len(self.rows)}
            for admitted,key in ((True,"false_clearance_upper"),(False,"nonadmitted_positive_upper")):
                ids=self.orders.get((p,admitted),[])
                if not ids:v[key]=None;v[key+"_sampled"]=0;continue
                n=self._look(ids)
                k=sum(self.labels[i] is None or self.labels[i]==(0 if admitted else 1) for i in ids[:n])
                v[key]=interval(len(ids),n,k,self.alpha)[1]/len(ids)
                v[key+"_sampled"]=n
            out[p]=v
        return out
    def next_batch(self,budget,mode="targeted"):
        if self.pending is not None:raise ValueError("finish pending batch")
        if mode!="targeted" or type(budget) is not int or budget<0:raise ValueError("invalid request")
        candidates=[]
        risk=self.risk()
        for (p,a),ids in self.orders.items():
            n=self._look(ids)
            nxt=next((v for v in looks(len(ids)) if v>n),None)
            if nxt is None:continue
            missing=[i for i in ids[:nxt] if i not in self.labels]
            if not missing or len(missing)>budget:continue
            # Spend on admitted sets first; compare by maximum possible
            # unresolved mass per newly queried label, not a claim of optimality.
            key="false_clearance_upper" if a else "nonadmitted_positive_upper"
            priority=(int(a),risk[p][key]*(nxt-n)/len(ids)/len(missing),len(ids),p)
            candidates.append((priority,missing))
        if not candidates:return []
        self.pending=tuple(max(candidates,key=lambda x:x[0])[1]);return list(self.pending)
    def submit(self,labels):
        if self.pending is None or set(labels)!=set(self.pending):raise ValueError("return every requested label, unresolved=null")
        if any(v is not None and (type(v) is not int or v not in (0,1)) for v in labels.values()):raise ValueError("invalid label")
        if set(labels)&set(self.labels):raise ValueError("duplicate label")
        self.labels.update(labels);self.pending=None
