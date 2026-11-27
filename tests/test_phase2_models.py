import copy
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from zhixun.phase2_models import KEY,enable_stage_head,fit_gas_kernel,fit_stage_tree
from zhixun.vendor.model import Model

class StageFloorModelsTests(unittest.TestCase):
    def test_kernel_roundtrip_and_unchanged_parent(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(72,128));y=np.tile(np.arange(6),12)
        parent=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],x,y)
        parent.meta['profile']='A';before=copy.deepcopy(parent.params)
        model,_=fit_gas_kernel(parent,x,y)
        self.assertNotIn(KEY,parent.meta)
        for k in before:np.testing.assert_array_equal(before[k],parent.params[k])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.npz';model.save(p);restored=enable_stage_head(Model.load(p))
            np.testing.assert_array_equal(model.predict(x),restored.predict(x))
            np.testing.assert_allclose(restored.predict(x).sum(axis=1),1)

    def test_tree_caps_and_digest_rejection(self):
        rng=np.random.default_rng(13);x=rng.normal(size=(1000,4));y=np.maximum(0,70+35*np.tanh(x[:,0]))
        parent=Model('regression',[str(i) for i in range(4)],[],x,y);parent.meta['profile']='C'
        model,_=fit_stage_tree(parent,x,y,trees=30,up_cap=8.,down_cap=12.,soft_scale=10.,min_leaf=25)
        shift=model.predict(x)-parent.predict(x)
        self.assertLessEqual(shift.max(),8.+1e-10);self.assertGreaterEqual(shift.min(),-12.-1e-10)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.npz';model.save(p);restored=enable_stage_head(Model.load(p))
            np.testing.assert_array_equal(model.predict(x),restored.predict(x))
        bad=copy.deepcopy(model);bad.meta[KEY]['sha256']='0'*64
        with self.assertRaises(ValueError):enable_stage_head(bad)

    def test_training_timeout_preserves_parent(self):
        x=np.ones((20,2));y=np.arange(20,dtype=float)
        parent=Model('regression',['a','b'],[],x,y);parent.meta['profile']='B'
        with self.assertRaises(TimeoutError):fit_stage_tree(parent,x,y,deadline=0.)
        self.assertNotIn(KEY,parent.meta)

if __name__=='__main__':unittest.main()
