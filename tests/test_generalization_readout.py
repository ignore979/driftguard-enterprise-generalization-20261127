import copy
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_boost_runtime import fit_bounded_boost,enable_bounded_boost
from zhixun.generalization_readout import fit_readout,enable_readout,correction,KEY
from zhixun.c_shadow import prefix

class GeneralizationReadoutTests(unittest.TestCase):
    def test_positive_trust_does_not_clip_existing_parent_or_block_negative_repair(self):
        base=np.array([100.,230.,335.,335.]);raw=np.array([100.,100.,100.,-60.])
        p={'task':'C','target':'residual','share':.5,'guard_near':False,'cap':None,'up_ceiling':250.}
        np.testing.assert_array_equal(correction(base,raw,p),[150.,250.,335.,305.])

    def test_legacy_tree_parent_roundtrip_ancestry_and_corrupt_state(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(240,24));x[:,21]=np.where(np.arange(240)%2,10.,0.)
        y=np.maximum(0,100+12*x[:,0]-8*x[:,1])
        paths=[f'[["key","sensors"],["index",{i}]]' for i in range(21)]+[
            '[["key","settings"],["index",0]]','[["key","settings"],["index",1]]','[["key","settings"],["index",2]]']
        parent=Model('regression',paths,[],x,y,hidden=8,seed=42,learning_rate=.001,batch_size=64);parent.meta['profile']='C'
        parent=fit_bounded_boost(parent,x,y,deadline=time.monotonic()+30)[0]
        before={k:v.copy() for k,v in parent.params.items()};mean=parent.mean.copy()
        model,_=fit_readout(parent,x,y,feature_mode='condition',trees=8,min_leaf=20,share=.5)
        model.meta[KEY]['up_ceiling']=250.
        predicted=model.predict(x)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'checkpoint.npz';model.save(p)
            restored=enable_readout(enable_bounded_boost(Model.load(p)))
            np.testing.assert_array_equal(predicted,restored.predict(x))
        for k,v in before.items():np.testing.assert_array_equal(v,parent.params[k]);np.testing.assert_array_equal(v,model.params[k])
        np.testing.assert_array_equal(mean,model.mean)
        raw=prefix(model);self.assertNotIn(KEY,raw.meta);self.assertNotIn('c_bounded_boost',raw.meta)
        np.testing.assert_array_equal(Model.predict(parent,x),raw.predict(x))
        corrupted=copy.deepcopy(model);corrupted.meta[KEY]['sha256']='0'*64
        with self.assertRaises(ValueError):enable_readout(corrupted)

    def test_deadline_does_not_leave_partial_candidate(self):
        x=np.arange(80,dtype=float).reshape(20,4);y=np.arange(20,dtype=float)
        parent=Model('regression',['a','b','c','d'],[],x,y,hidden=4,seed=42,learning_rate=.001,batch_size=8);parent.meta['profile']='B'
        with self.assertRaises(TimeoutError):fit_readout(parent,x,y,deadline=time.monotonic()-1)
        self.assertNotIn(KEY,parent.meta)

    def test_cached_proposal_needs_identical_training_state_and_recovers_corruption(self):
        from unittest.mock import patch
        from zhixun.c_generalization_runtime import complete_candidate
        from zhixun.data import Dataset
        import zhixun.c_generalization_runtime as runtime
        rng=np.random.default_rng(16);x=rng.normal(size=(240,24));x[:,21]=0.
        y=np.maximum(0,100+10*x[:,0])
        paths=[f'[["key","sensors"],["index",{i}]]' for i in range(21)]+[
            '[["key","settings"],["index",0]]','[["key","settings"],["index",1]]','[["key","settings"],["index",2]]']
        parent=Model('regression',paths,[],x,y,hidden=8,seed=42,learning_rate=.001,batch_size=64);parent.meta['profile']='C'
        data=Dataset(tuple(map(str,range(240))),x,y,frozenset())
        with tempfile.TemporaryDirectory() as temp,patch.object(runtime,'fit_readout',wraps=runtime.fit_readout) as fit:
            state=Path(temp);args=dict(state=state,panel_revision='panel',raw_sha='same-native-parent')
            first,a=complete_candidate(parent,data,1,time.monotonic()+30,**args)
            second,b=complete_candidate(parent,data,2,time.monotonic()+30,**args)
            self.assertFalse(a['cache_hit']);self.assertTrue(b['cache_hit']);self.assertEqual(fit.call_count,1)
            np.testing.assert_array_equal(first.predict(x),second.predict(x))
            (state/'c-complete-proposal/checkpoint.npz').write_bytes(b'corrupt')
            restored,c=complete_candidate(parent,data,3,time.monotonic()+30,**args)
            self.assertFalse(c['cache_hit']);self.assertEqual(c['cache_recovery'],'ValueError');self.assertEqual(fit.call_count,2)
            np.testing.assert_array_equal(first.predict(x),restored.predict(x))
