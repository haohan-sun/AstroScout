import unittest
from astroscout.apes import Target,select
from scripts.benchmark_apes import simulate,workload
class TestAPES(unittest.TestCase):
 def test_no_background_displacement(self):
  x=Target('old',last_attempt=0);a=Target('a',pending=[50],version=1);b=Target('b',pending=[49],version=1)
  self.assertEqual({y.oid for y in select([x,a,b],50,2,variant='recent')},{'a','b'})
 def test_slack(self):
  x=Target('old',last_attempt=0);a=Target('a',pending=[50],version=1)
  self.assertEqual([y.oid for y in select([x,a],50,2,variant='recent')],['a','old'])
 def test_backoff(self):
  x=Target('a',pending=[0]);x.attempt(2,False);self.assertEqual(x.retry_at,4);self.assertFalse(select([x],3,1,variant='recent'));self.assertTrue(select([x],4,1,variant='recent'))
 def test_budget_and_determinism(self):
  t=workload(100,'overload');a=simulate(t,'apes',variant='recent');b=simulate(t,'apes',variant='recent');self.assertEqual(a,b);self.assertLessEqual(a['queries'],168)
 def test_legacy_rr(self):
  r=simulate(workload(200,'sparse'),'round_robin');self.assertEqual(r['queries'],168)
 def test_no_future_labels(self):
  a=Target('a',pending=[1],priority=1);b=Target('b',pending=[1],priority=1)
  self.assertEqual(select([a,b],2,1,variant='recent')[0].oid,'a')
if __name__=='__main__':unittest.main()
