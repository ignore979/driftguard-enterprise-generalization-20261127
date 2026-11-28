import unittest,copy,tempfile
from pathlib import Path
import numpy as np
from zhixun.vendor.model import Model
from zhixun.a_gas_runtime import enable_gas_head
from zhixun.stage_calibration import fit_gas_calibration,enable_calibration
from zhixun.gas_gain_scheme import gain_views,fit_gain_scheme
class GasGainSchemeTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.x=np.random.default_rng(42).normal(2,1,(120,128));cls.y=np.tile(np.arange(6),20)
  m=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],cls.x,cls.y);m.meta['profile']='A'
  cls.parent=fit_gas_calibration(m,cls.x,cls.y,noise=.04,share=.85,toluene_penalty=1.)[0]
 def test_legacy_protocol_exactly_reproduces_deployed_scores(self):
  m,_=fit_gain_scheme(self.parent,self.x,self.y,noise=.04,group_size=1,symmetric=False,share=.85)
  np.testing.assert_array_equal(m.predict(self.x),self.parent.predict(self.x))
 def test_grouped_views_are_paired_and_keep_real_rows_labels(self):
  x=np.ones((120,128));a,y=gain_views(x,self.y,noise=.04,group_size=8,symmetric=True)
  np.testing.assert_array_equal(a[:120],x);np.testing.assert_array_equal(y,np.tile(self.y,7))
  for i in (1,3,5):
   g=np.log(a[i*120]);np.testing.assert_allclose(g.reshape(16,8),np.repeat(g.reshape(16,8)[:,:1],8,axis=1),atol=1e-14)
   np.testing.assert_allclose(a[i*120:(i+1)*120]*a[(i+1)*120:(i+2)*120],1,atol=1e-14)
 def test_fitting_preserves_parent_optimizer_and_roundtrip(self):
  before=copy.deepcopy(self.parent);m,_=fit_gain_scheme(self.parent,self.x,self.y)
  for field in ('params','first','second'):
   for k,v in getattr(before,field).items():np.testing.assert_array_equal(v,getattr(m,field)[k]);np.testing.assert_array_equal(v,getattr(self.parent,field)[k])
  np.testing.assert_array_equal(self.parent.predict(self.x),before.predict(self.x))
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'checkpoint.npz';m.save(p);q=enable_calibration(enable_gas_head(Model.load(p)));np.testing.assert_array_equal(q.predict(self.x),m.predict(self.x))
 def test_bad_protocol_and_missing_real_class_are_rejected(self):
  for kw in ({'group_size':7},{'noise':float('nan')},{'symmetric':1}):
   with self.assertRaises(ValueError):gain_views(self.x,self.y,**{'noise':.04,**kw})
  with self.assertRaises(ValueError):gain_views(self.x[self.y!=5],self.y[self.y!=5],noise=.04)
