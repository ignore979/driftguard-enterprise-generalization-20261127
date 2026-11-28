import copy,os,time,unittest
from unittest.mock import patch
import numpy as np
from zhixun.vendor.model import Model
from zhixun.data import Dataset
from zhixun.contest_next_runtime import candidate_for
from zhixun.a_next_round import train_candidate
from zhixun.gas_gain_scheme import fit_gain_scheme,KEY
class GroupedGainRuntimeTests(unittest.TestCase):
 def test_flagged_first_round_matches_the_explicit_training_recipe(self):
  rng=np.random.default_rng(42);x=rng.normal(2,1,(120,128));y=np.tile(np.arange(6),20)
  p=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],x,y);p.meta['profile']='A'
  d=Dataset(tuple(map(str,range(120))),x,y,frozenset());expected,_,_=train_candidate(p,d,1,time.monotonic()+60,defer_readout=True);expected,_=fit_gain_scheme(expected,x,y,noise=.02,group_size=16,symmetric=True,share=.85)
  with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1','DRIFTGUARD_A_GROUPED_GAIN':'1'}):actual,_,info=candidate_for('A',p,d,1,time.monotonic()+60)
  np.testing.assert_array_equal(actual.predict(x),expected.predict(x));self.assertIn('not_production',info['stage_calibration']['experiment_status'])
  for name in ('params','first','second'):
   for k,v in getattr(expected,name).items():np.testing.assert_array_equal(v,getattr(actual,name)[k])
 def test_adopted_recipe_survives_following_round_flag_change(self):
  rng=np.random.default_rng(7);x=rng.normal(2,1,(120,128));y=np.tile(np.arange(6),20);p=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],x,y);p.meta['profile']='A';d=Dataset(tuple(map(str,range(120))),x,y,frozenset())
  with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1','DRIFTGUARD_A_GROUPED_GAIN':'1'}):p,_,_=candidate_for('A',p,d,1,time.monotonic()+60)
  with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1','DRIFTGUARD_A_GROUPED_GAIN':'0'}):q,_,_=candidate_for('A',p,d,2,time.monotonic()+60)
  self.assertEqual(q.meta[KEY],p.meta[KEY])
