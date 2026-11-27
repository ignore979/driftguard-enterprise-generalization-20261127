import tempfile
from pathlib import Path
import unittest
import numpy as np
from zhixun.vendor.model import Model
from zhixun.a_gas_runtime import fit_gas_head,enable_gas_head
from zhixun.stage_calibration import GAS_KEY,SAFETY_KEY,fit_gas_calibration,fit_bearing_safety,enable_calibration

class StageCalibrationTests(unittest.TestCase):
    def test_augmentation_does_not_fake_rare_class_support(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(12,128));y=np.tile(np.arange(6),2)
        parent=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],x,y)
        parent.meta['profile']='A';model,audit=fit_gas_calibration(parent,x,y,noise=.1)
        self.assertNotIn(GAS_KEY,model.meta)
        self.assertIn('insufficient_real_class_support',audit['strategy'])

    def test_gain_calibration_keeps_cpu_parameters_and_roundtrips(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(120,128));y=np.tile(np.arange(6),20)
        parent=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],x,y)
        parent.meta['profile']='A';parent=fit_gas_head(parent,x,y)[0]
        model,audit=fit_gas_calibration(parent,x,y,noise=.04,share=.85,toluene_penalty=.5)
        self.assertNotIn(GAS_KEY,parent.meta);self.assertEqual(audit['derived_rows'],840)
        for k in parent.params:np.testing.assert_array_equal(parent.params[k],model.params[k])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'c.npz';model.save(p);loaded=enable_calibration(enable_gas_head(Model.load(p)))
            np.testing.assert_array_equal(model.predict(x),loaded.predict(x))

    def test_failure_safety_only_shortens_nonnegative_predictions(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(1200,4));y=np.where(x[:,0]>.3,40.,400.)
        parent=Model('regression',['a','b','c','d'],[],x,y);parent.meta['profile']='B'
        model,_=fit_bearing_safety(parent,x,y,threshold=.5)
        pred=model.predict(x)
        self.assertTrue(np.all(pred>=0));self.assertTrue(np.all(pred<=parent.predict(x)+1e-10))
        self.assertLess(float(np.min(pred-parent.predict(x))),-1.)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'c.npz';model.save(p);loaded=enable_calibration(Model.load(p))
            np.testing.assert_array_equal(pred,loaded.predict(x))

if __name__=='__main__':unittest.main()
