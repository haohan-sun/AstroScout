import unittest
from astroscout.apes import Target,select
from scripts.replay_trace import load,replay
from pathlib import Path
class GuardTest(unittest.TestCase):
 def test_one_slot(self):
  old=Target('old',last_attempt=0); a=Target('a',first=47,pending=[47,48],version=2);b=Target('b',first=47,pending=[47],version=1)
  self.assertEqual([x.oid for x in select([old,a,b],48,2,policy='guard48',variant='recent')],['old','a'])
 def test_guard_respects_retry(self):
  old=Target('old',last_attempt=0,retry_at=60);a=Target('a',pending=[48],version=1)
  self.assertEqual([x.oid for x in select([old,a],48,2,policy='guard_proactive48',variant='recent')],['a'])
 def test_proactive_budget(self):
  xs=[Target(str(i),last_attempt=0) for i in range(5)];r=select(xs,48,2,policy='guard_proactive48',variant='recent');self.assertEqual([x.oid for x in r],['0','1'])
 def test_counterfactual_replay_deterministic(self):
  root=Path(__file__).resolve().parents[2]/'results/trace_rest';d=load(root)
  a,_,records=replay(d,'apes',100,'recent',2,30,12,availability=.85,endpoint='strict');b,_,_=replay(d,'apes',100,'recent',2,30,12,availability=.85,endpoint='strict',collect_records=False);self.assertEqual(a,b)
  rounds={}
  for row in records:
   c=rounds.setdefault(row['round'],[0,0]);c[0]+=sum(not r['provider'].startswith('local_') for r in row['calls']);c[1]+=1
  self.assertTrue(all(c<=12 and b<=2 for c,b in rounds.values()))
if __name__=='__main__':unittest.main()
