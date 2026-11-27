import copy,tempfile,unittest
from pathlib import Path
import numpy as np
from zhixun.vendor.model import Model
from zhixun.a_gas_runtime import fit_gas_head
from zhixun.robust_gas import fit_robust_gas,enable_robust_gas,features,KEY

class RobustGasContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(582)
        cls.y=np.repeat(np.arange(6),16)
        cls.x=np.exp(rng.normal(size=(96,128)))
        cls.parent=Model('classification',[f'inputs.features.{i}' for i in range(128)],
             ['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],cls.x,cls.y)
        cls.parent.meta['profile']='A'
    def test_unaugmented_head_matches_existing_gas_readout(self):
        legacy,_=fit_gas_head(copy.deepcopy(self.parent),self.x,self.y)
        candidate,_=fit_robust_gas(self.parent,self.x,self.y,noise=0.,ridge=.03,share=.65)
        np.testing.assert_allclose(candidate.predict(self.x),legacy.predict(self.x),atol=1e-10,rtol=1e-10)
    def test_parent_tensor_optimizer_and_scalers_unchanged(self):
        m,_=fit_robust_gas(self.parent,self.x,self.y)
        self.assertNotIn(KEY,self.parent.meta)
        for k in ('params','first','second'):
            for n,a in getattr(self.parent,k).items():np.testing.assert_array_equal(a,getattr(m,k)[n])
        np.testing.assert_array_equal(m.mean,self.parent.mean)
        np.testing.assert_array_equal(m.scale,self.parent.scale)
    def test_checkpoint_roundtrip_and_empty_input(self):
        m,_=fit_robust_gas(self.parent,self.x,self.y,transforms=('shape','root'))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'checkpoint.npz';m.save(p);restored=enable_robust_gas(Model.load(p))
        np.testing.assert_array_equal(m.predict(self.x),restored.predict(self.x))
        self.assertEqual(restored.predict(self.x[:0]).shape,(0,6))
        np.testing.assert_allclose(restored.predict(self.x).sum(1),1.,atol=1e-12)
    def test_readout_features_invariant_to_rowwide_gain(self):
        m,_=fit_robust_gas(self.parent,self.x,self.y)
        h=m.meta[KEY]['heads'][0];g=np.exp(np.linspace(-5,5,len(self.x)))[:,None]
        np.testing.assert_allclose(features(self.x,h),features(self.x*g,h),atol=1e-11)
    def test_corrupt_head_and_missing_training_class_rejected(self):
        m,_=fit_robust_gas(self.parent,self.x,self.y)
        m.meta[KEY]['heads'][0]['temperature']=float('nan')
        with self.assertRaises(ValueError):enable_robust_gas(m)
        with self.assertRaises(ValueError):fit_robust_gas(self.parent,self.x[self.y!=5],self.y[self.y!=5])
if __name__=='__main__':unittest.main()
