import copy
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_boost_runtime import HEAD_KEY
from zhixun.contest_next_runtime import end_c_candidate

class JointRefreshTests(unittest.TestCase):
    def test_complete_proposal_is_tested_after_stale_intermediate_rejection(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(20,2));y=np.arange(20,dtype=float)
        parent=Model('regression',['a','b'],[],x,y);parent.meta['profile']='C'
        proposal=copy.deepcopy(parent);proposal.params['b2'][0]+=1.
        before={'overall':{'rmse':50.,'mae':35.,'nasa_reference_sum':100.,'overestimate_p95':70.},
                'lifetime':{'0-50':{'rmse':20.,'overestimate_p95':40.}}}
        after=copy.deepcopy(before);after['overall']['rmse']=49.
        updated=copy.deepcopy(proposal)
        with patch.dict(os.environ,{'DRIFTGUARD_C_JOINT_REFRESH':'1'}), \
             patch('zhixun.contest_next_runtime.fit_bounded_boost',return_value=(updated,{})) as fit, \
             patch('zhixun.contest_next_runtime.measurements',return_value=({},after)):
            result,audit=end_c_candidate(proposal,before,parent,before,False,SimpleNamespace(x=x,y=y),None,float('inf'))
        self.assertIs(result,updated)
        self.assertEqual(fit.call_args.args[0].params['b2'][0],proposal.params['b2'][0])
        self.assertEqual(audit['result'],'passed')

if __name__=='__main__':unittest.main()
