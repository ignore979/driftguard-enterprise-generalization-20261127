import copy
import math
import unittest
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_boost_runtime import fit_bounded_boost,CAP_CYCLES,SOFT_SCALE
from zhixun.c_round_model import continue_c

class FrozenHeadContinuationTests(unittest.TestCase):
    def test_training_uses_residual_target_and_keeps_received_tree(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(1400,4));y=90.+35.*np.tanh(x[:,0])
        parent=Model('regression',['a','b','c','d'],[],x,y);parent.meta['profile']='C'
        parent.fit(x,y,3);parent,_=fit_bounded_boost(parent,x,y,deadline=math.inf)
        corrected=y-CAP_CYCLES*np.tanh(parent.booster.predict(parent.normalized(x).astype(np.float32),num_threads=1)/SOFT_SCALE)
        direct=copy.deepcopy(parent);direct.meta['learning_rate']=.0003;direct.fit(x,corrected,2)
        candidate,_,audit=continue_c(parent,x,y,epochs=2,learning_rate=.0003,strategy='plain',respect_frozen_head=True)
        self.assertTrue(audit['frozen_head_aware'])
        self.assertEqual(parent.meta['c_bounded_boost'],candidate.meta['c_bounded_boost'])
        for k in direct.params:np.testing.assert_array_equal(direct.params[k],candidate.params[k])
        np.testing.assert_array_equal(direct.predict(x),candidate.predict(x))

if __name__=='__main__':unittest.main()
