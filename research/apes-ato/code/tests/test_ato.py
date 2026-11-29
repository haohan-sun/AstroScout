import unittest
from pathlib import Path
from collections import defaultdict
from astroscout.ato import Router,ROUTES,CONTEXT
from scripts.replay_trace import load
from scripts.replay_ato import replay_ato

class TestATO(unittest.TestCase):
 def test_update_only_after_result(self):
  r=Router(['SIMBAD','SIMBAD_mirror']);self.assertEqual(r.ranked('SIMBAD'),['SIMBAD','SIMBAD_mirror'])
  r.update('SIMBAD',False,2.,0);r.update('SIMBAD_mirror',True,.2,0)
  self.assertAlmostEqual(r.beliefs['SIMBAD'].alpha,.9);self.assertAlmostEqual(r.beliefs['SIMBAD'].beta,1.9)
  self.assertEqual(r.ranked('SIMBAD')[0],'SIMBAD_mirror');self.assertEqual(r.probe_route(CONTEXT,12),'SIMBAD');self.assertIsNone(r.probe_route(CONTEXT,11))
 def test_context_only_and_budget(self):
  data=load(Path('../results/trace_rest'));r,l,rec=replay_ato(data,'apes',100,'recent',1,15,6,endpoint='context')
  rounds=defaultdict(list)
  for b in rec:
   rounds[b['round']].extend(b['calls'])
   self.assertTrue(all(c['provider'] in ['SIMBAD','SIMBAD_mirror','NED','Pan-STARRS','local_psf','local_zogy'] for c in b['calls']))
  for rows in rounds.values():
   self.assertLessEqual(sum(not c['provider'].startswith('local_') for c in rows),6)
   self.assertLessEqual(sum(c['seconds'] for c in rows),15+1e-8)
  self.assertGreater(r['multinight_coverage_6h'],0)
 def test_strict_failure_does_not_clear(self):
  d=load(Path('../results/trace_rest'));r,l,rec=replay_ato(d,'apes',100,'recent',2,30,12,endpoint='strict')
  self.assertEqual(r['coverage_12h'],0);self.assertTrue(all(not b.get('bundle_complete',False) for b in rec))
  self.assertGreater(r['early_stops'],0)
  for b in rec:
   if b.get('health_probe'):continue
   vals=list(b['tool_group_outcomes'].values());self.assertTrue(False in vals);self.assertFalse(vals[-1]);self.assertTrue(all(vals[:-1]))
 def test_labels_do_not_change_policy(self):
  d=load(Path('../results/trace_rest'));a=replay_ato(d,'apes',100,'recent',2,30,12,endpoint='strict',availability=.85)
  e=(*d[:3],{},*d[4:]);b=replay_ato(e,'apes',100,'recent',2,30,12,endpoint='strict',availability=.85)
  self.assertEqual(a[2],b[2])
if __name__=='__main__':unittest.main()
