"""Design-based current-cohort risk certificates, robust to population shift.

Freeze the cohort and policy decisions BEFORE random sampling. Uniform random
permutations within prediction-signature strata, predeclared looks and a union
bound permit adaptive allocation/selection. No guarantee for future cohorts.
"""
import math
import random
from collections import defaultdict
from functools import lru_cache
from scipy.stats import hypergeom

def looks(n):
    if type(n) is not int or n<1:raise ValueError("invalid stratum size")
    return tuple(sorted({n,*[2**k for k in range(3,n.bit_length()) if 2**k<n]}))

@lru_cache(maxsize=100000)
def interval(N,n,k,alpha):
    """Two-sided exact count interval; alpha is per tail."""
    if not (0<=k<=n<=N and 0<alpha<1):raise ValueError("invalid count")
    if n==0:return 0,N
    if n==N:return k,k
    a,b=k,N-n+k
    # P_K(X>=k) increases in K.
    l,h=a,b
    while l<h:
        m=(l+h)//2
        if hypergeom.sf(k-1,N,m,n)>=alpha:l,h=l,m
        else:l=m+1
    lower=l
    l,h=a,b
    # P_K(X<=k) decreases in K.
    while l<h:
        m=(l+h+1)//2
        if hypergeom.cdf(k,N,m,n)>=alpha:l=m
        else:h=m-1
    return lower,l

class Audit:
    def __init__(self,rows,policies,seed,alpha=.05):
        if not rows or not policies or len(set(policies))!=len(policies) or not 0<alpha<1:
            raise ValueError("invalid frozen cohort")
        self.policies=tuple(policies);self.groups=defaultdict(list)
        self.rows={}
        for r in rows:
            ident=r["id"];sig=tuple(r["decisions"][p] for p in policies)
            if not isinstance(ident,str) or not ident or ident in self.rows or any(type(v) is not int or v not in (-1,0,1) for v in sig):
                raise ValueError("invalid frozen decision")
            self.rows[ident]=sig;self.groups[sig].append(ident)
        rng=random.Random(seed)
        for sig,ids in sorted(self.groups.items()):
            ids.sort();rng.shuffle(ids)
        self.alpha=alpha/(2*sum(len(looks(len(g))) for g in self.groups.values()))
        self.labels={};self.pending=None
    def counts(self,sig):
        ids=self.groups[sig];n=0;k=0;unknown=0
        for i in ids:
            if i not in self.labels:break
            n+=1;y=self.labels[i]
            k+=int(y==1);unknown+=int(y is None)
        return n,k,unknown
    def bounds(self):
        out={}
        for sig,ids in self.groups.items():
            N=len(ids);n,k,u=self.counts(sig)
            if n==0:out[sig]=(0,N);continue
            if n not in looks(N):raise ValueError("not a declared look")
            # Unknown adjudications may be arbitrarily selected: monotonic
            # inversion over every possible completion of sampled labels.
            lo=interval(N,n,k,self.alpha)[0]
            hi=interval(N,n,k+u,self.alpha)[1]
            out[sig]=(lo,hi)
        return out
    def risk(self):
        box=self.bounds();out={}
        for j,p in enumerate(self.policies):
            groups=[(sig[j],len(ids),*box[sig]) for sig,ids in self.groups.items()]
            P=sum(N for d,N,L,U in groups if d==1)
            Q=sum(N for d,N,L,U in groups if d==0)
            fp=sum(N-L for d,N,L,U in groups if d==1)
            fn=sum(U for d,N,L,U in groups if d==0)
            # Sharp maxima over the simultaneous stratum count box, allowing
            # all unobserved labels. Denominator zero gives undefined risk;
            # conservatively return 1 if no true members can be guaranteed.
            other0=sum(N-U for d,N,L,U in groups if d!=1)
            other1=sum(L for d,N,L,U in groups if d!=0)
            fpr=fp/(fp+other0) if fp+other0 else 1.
            fnr=fn/(fn+other1) if fn+other1 else 1.
            out[p]={"coverage":(P+Q)/len(self.rows),
                "wrong_admission_class0_upper":fpr,"wrong_admission_class1_upper":fnr,
                "false_positive_among_predicted_positive_upper":fp/P if P else None,
                "selective_error_upper":(fp+fn)/(P+Q) if P+Q else None}
        return out
    def next_batch(self,budget,mode="width"):
        if self.pending is not None:raise ValueError("finish pending audit batch")
        if type(budget) is not int or budget<0:raise ValueError("invalid budget")
        box=self.bounds();choices=[]
        for sig,ids in self.groups.items():
            n,k,u=self.counts(sig);N=len(ids)
            future=next((v for v in looks(N) if v>n),None)
            if future is None or future-n>budget:continue
            c=future-n
            if mode=="proportional":priority=N/(n+1)
            elif mode=="width":
                # Expected contraction proxy, not an optimal allocation claim.
                # Strata with wider count uncertainty affect several shared policies.
                priority=(box[sig][1]-box[sig][0])*(1-math.sqrt((n+1)/(future+1)))/c
            else:raise ValueError("unknown allocation")
            choices.append((priority,N,sig,n,future))
        if not choices:return []
        _,_,sig,n,future=max(choices)
        self.pending=tuple(self.groups[sig][n:future])
        return list(self.pending)
    def submit(self,labels):
        if self.pending is None or set(labels)!=set(self.pending):
            raise ValueError("all requested audits must be returned; unresolved=null")
        if any(y is not None and (type(y) is not int or y not in (0,1)) for y in labels.values()):
            raise ValueError("invalid independent label")
        self.labels.update(labels);self.pending=None


@lru_cache(maxsize=10000)
def uniform_class_upper(N,n,m,k,alpha):
    # Condition on observing m members of the class in a uniform sample.
    # The true class size is unknown, but lies in [m, N-n+m].
    # Invert the hypergeometric tail for every compatible class size.
    import numpy as np
    if not (0<=k<=m<=n<=N and 0<alpha<1):raise ValueError("invalid sample")
    if not m:return 1.
    sizes=np.arange(m,N-n+m+1,dtype=np.int64)
    lo=np.full_like(sizes,k);hi=sizes-m+k
    while np.any(lo<hi):
        mid=(lo+hi+1)//2
        ok=hypergeom.cdf(k,sizes,mid,m)>=alpha
        lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid-1)
    return float(np.max(lo/sizes))


class UniformAudit:
    """Direct class-risk certification with unknown true class sizes.

    A single uniformly randomized ordering is shared by all frozen policies.
    Multiple predetermined looks and both class risks share the error budget.
    Unresolved sampled labels are maximized over, not dropped.
    """
    def __init__(self,rows,policies,seed,alpha=.05):
        checked=Audit(rows,policies,seed,alpha)
        self.rows=checked.rows;self.policies=checked.policies
        self.order=sorted(self.rows);random.Random(seed).shuffle(self.order)
        N=len(self.order)
        self.looks=tuple(sorted({N,*[v for v in (40,80,160,320,480) if v<N]}))
        self.alpha=alpha/(2*len(self.policies)*len(self.looks))
        self.labels={};self.pending=None
    def next_batch(self,budget,mode="uniform"):
        if self.pending is not None:raise ValueError("finish pending batch")
        if mode!="uniform" or type(budget) is not int or budget<0:
            raise ValueError("invalid uniform request")
        n=len(self.labels)
        nxt=next((v for v in self.looks if v>n),None)
        if nxt is None or nxt-n>budget:return []
        self.pending=tuple(self.order[n:nxt])
        return list(self.pending)
    def submit(self,labels):
        if self.pending is None or set(labels)!=set(self.pending):
            raise ValueError("all requested audits must be returned; unresolved=null")
        if any(y is not None and (type(y) is not int or y not in (0,1)) for y in labels.values()):
            raise ValueError("invalid independent label")
        self.labels.update(labels);self.pending=None
    def risk(self):
        N=len(self.order);n=len(self.labels)
        if n and n not in self.looks:raise ValueError("not a declared look")
        out={}
        for j,p in enumerate(self.policies):
            v={"coverage":sum(d[j]>=0 for d in self.rows.values())/N}
            for cls in (0,1):
                known=[i for i,y in self.labels.items() if y==cls]
                unknown=[i for i,y in self.labels.items() if y is None]
                k=sum(self.rows[i][j]==1-cls for i in known)
                u=sum(self.rows[i][j]==1-cls for i in unknown)
                m=len(known)
                # For each possible number of unresolved labels belonging to
                # this class, choose the maximal possible number of errors.
                # The one-sided bound is monotone in observed error count.
                upper=1. if m==0 else max(uniform_class_upper(N,n,m+a,k+min(a,u),self.alpha)
                                           for a in range(len(unknown)+1))
                v["wrong_admission_class"+str(cls)+"_upper"]=upper
            out[p]=v
        return out
