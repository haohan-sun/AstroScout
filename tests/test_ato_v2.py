import unittest,copy
from pathlib import Path
from collections import defaultdict
from astroscout.ato_v2 import AdaptiveRouter,ROUTES
from scripts.replay_trace import load
from scripts.replay_ato_v2 import replay_v2

ROOT=Path(__file__).resolve().parents[2]/'results'/'trace_rest'
if not ROOT.exists(): ROOT=Path(__file__).resolve().parents[1]/'research'/'verification-replay'/'trace_rest'
class CorrectedATOTests(unittest.TestCase):
 def test_budget_censor_is_not_failure(self):
  r=AdaptiveRouter({'SIMBAD':[],'SIMBAD_mirror':[]});old=copy.deepcopy(r.beliefs['SIMBAD'])
  r.observe('SIMBAD',False,.01,7,censored=True);self.assertEqual(old,r.beliefs['SIMBAD'])
  r.observe('SIMBAD',False,.01,7);self.assertLess(r.beliefs['SIMBAD'].p,old.p);self.assertEqual(r.beliefs['SIMBAD'].last_round,7)
 def test_discount_ablation_keeps_latency_learning(self):
  r=AdaptiveRouter({'SIMBAD':[]},gamma=1);r.observe('SIMBAD',True,3.,1)
  self.assertEqual(r.beliefs['SIMBAD'].alpha,2);self.assertAlmostEqual(r.beliefs['SIMBAD'].latency,1.2)
 def test_all_executors_budget_and_label_independence(self):
  d=load(ROOT);e=(*d[:3],{},*d[4:]);
  for mode in ('fixed','routing','required','static','ts','ato'):
   a=replay_v2(d,'apes',100,'recent',2,15,8,endpoint='strict',availability=.85,mode=mode,cached=mode=='ato')
   b=replay_v2(e,'apes',100,'recent',2,15,8,endpoint='strict',availability=.85,mode=mode,cached=mode=='ato')
   self.assertEqual(a[2],b[2]);by=defaultdict(list)
   for row in a[2]:by[row['round']].extend(row['calls'])
   for calls in by.values():
    self.assertLessEqual(sum(not x['provider'].startswith('local_') for x in calls),8)
    self.assertLessEqual(sum(x['seconds'] for x in calls),15+.03) # legacy kernel log can show requested rather than charged ms
 def test_version_cache_never_crosses_versions(self):
  d=load(ROOT);r,_,records=replay_v2(d,'apes',100,'recent',2,30,12,endpoint='strict',availability=.85,cached=True)
  self.assertGreater(r['cache_hits'],0);known=defaultdict(set)
  for row in records:
   if row.get('health_probe'):continue
   key=(row['oid'],row['version']);calls=row['calls']
   for g,ok in row['tool_group_outcomes'].items():
    if not ok:continue
    found=any(c['provider'] in ROUTES[g] and c['ok'] for c in calls)
    if not found and g!='Pan-STARRS':self.assertIn(g,known[key])
    if found and row['had_pending']:known[key].add(g)
 def test_missing_required_group_cannot_clear(self):
  d=load(ROOT);r,_,rows=replay_v2(d,'apes',100,'recent',2,30,12,endpoint='strict',cached=True)
  self.assertEqual(r['multinight_coverage_12h'],0);self.assertGreater(r['unresolved_versions'],0)
  self.assertTrue(all(not x.get('bundle_complete',False) for x in rows))
if __name__=='__main__':unittest.main()
