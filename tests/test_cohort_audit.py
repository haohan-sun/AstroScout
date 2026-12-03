import copy,math,unittest
from itertools import product
from scipy.stats import hypergeom
from astroscout.cohort_audit import Audit,UniformAudit,interval,uniform_class_upper,looks
from astroscout.cohort_audit_session import request,resolve,replay
from astroscout.candidate_review import digest

class CohortAuditTests(unittest.TestCase):
    def test_exact_count_coverage_exhaustive(self):
        alpha=.025
        for N in range(1,13):
            for K in range(N+1):
                for n in range(N+1):
                    miss=0.
                    for k in range(max(0,n-N+K),min(n,K)+1):
                        L,U=interval(N,n,k,alpha)
                        if not L<=K<=U:miss+=hypergeom.pmf(k,N,K,n)
                    self.assertLessEqual(miss,2*alpha+1e-10)
    def test_uniform_class_unknown_population_size(self):
        for N in range(1,9):
            for n in range(1,N+1):
                for M in range(1,N+1):
                    for m in range(max(1,n-N+M),min(n,M)+1):
                        for K in range(M+1):
                            miss=0.
                            for k in range(max(0,m-M+K),min(m,K)+1):
                                if uniform_class_upper(N,n,m,k,.05)+1e-12<K/M:miss+=hypergeom.pmf(k,M,K,m)
                            self.assertLessEqual(miss,.05+1e-10)
    def test_full_audit_and_unresolved_labels(self):
        rows=[{"id":str(i),"decisions":{"a":1 if i<4 else -1,"b":0 if i>=4 else -1}} for i in range(8)]
        truth={str(i):int(i%2==0) for i in range(8)}
        a=Audit(rows,["a","b"],123)
        while ids:=a.next_batch(8-len(a.labels)):
            a.submit({i:truth[i] for i in ids})
        self.assertEqual(a.risk()["a"]["wrong_admission_class0_upper"],.5)
        self.assertEqual(a.risk()["b"]["wrong_admission_class1_upper"],.5)
        b=Audit(rows,["a","b"],123)
        while ids:=b.next_batch(8-len(b.labels)):
            b.submit({i:None if i=="0" else truth[i] for i in ids})
        self.assertGreaterEqual(b.risk()["a"]["wrong_admission_class0_upper"],.5)
    def test_bound_for_all_feasible_stratum_completions(self):
        rows=[{"id":str(i),"decisions":{"a":d,"b":e}} for i,(d,e) in enumerate([(1,0),(1,-1),(0,1),(-1,-1),(0,0)])]
        a=Audit(rows,["a","b"],1)
        ids=a.next_batch(1);a.submit({ids[0]:1})
        u=a.risk()
        for v in product((0,1),repeat=5):
            if v[int(ids[0])]!=1:continue
            for p in ("a","b"):
                for cls in (0,1):
                    n=sum(y==cls for y in v)
                    if not n:continue
                    k=sum(y==cls and r["decisions"][p]==1-cls for r,y in zip(rows,v))
                    self.assertLessEqual(k/n,u[p]["wrong_admission_class"+str(cls)+"_upper"]+1e-12)
    def test_uniform_audit_unknown_labels_worst_completion(self):
        rows=[{"id":str(i),"decisions":{"a":1 if i<3 else 0}} for i in range(6)]
        a=UniformAudit(rows,["a"],11)
        ids=a.next_batch(6);self.assertEqual(len(ids),6)
        a.submit({str(i):i%2 if i<3 else None for i in range(6)})
        r=a.risk()["a"]
        for v in product((0,1),repeat=3):
            y=[0,1,0,*v]
            for cls in (0,1):
                n=sum(z==cls for z in y)
                if not n:continue
                k=sum(z==cls and row["decisions"]["a"]==1-cls for z,row in zip(y,rows))
                self.assertLessEqual(k/n,r["wrong_admission_class"+str(cls)+"_upper"]+1e-12)
    def test_journal_and_blinding(self):
        rows=[{"id":str(i),"oid":str(i),"survey":"rubin","decision_utc":"2026-01-01T00:00:00Z",
                "decisions":{"current":1,"baseline":-1}} for i in range(3)]
        base={"schema":"astroscout-cohort-audit-v1","rows":rows,"policies":["current","baseline"],"alpha":.05}
        s={"frozen":base,"digest":digest(base),"seed":123,"journal":[],"pending":None}
        blind=request(s,3);self.assertEqual(len(blind),3)
        self.assertNotIn("decisions",blind[0])
        with self.assertRaises(ValueError):resolve(s,[{"decision_id":blind[0]["id"],"label":None,"status":"unresolved"}])
        result=resolve(s,[{"decision_id":r["id"],"label":None,"status":"unresolved"} for r in blind])
        self.assertEqual(result["current"]["wrong_admission_class0_upper"],1.)
        self.assertEqual(len(replay(s).labels),3)
        x=copy.deepcopy(s);x["journal"][0]["ids"].reverse()
        with self.assertRaises(ValueError):replay(x)
if __name__=="__main__":unittest.main()
