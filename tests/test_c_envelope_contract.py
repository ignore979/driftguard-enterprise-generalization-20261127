import copy
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from zhixun.vendor.model import Model
from zhixun.contest_next_runtime import end_c_candidate,decision

class RiskEnvelopeContractTests(unittest.TestCase):
    def test_inner_and_outer_gates_use_same_confirmed_risk_envelope(self):
        x=np.arange(40,dtype=float).reshape(20,2);y=np.arange(20,dtype=float)
        parent=Model('regression',['a','b'],[],x,y);parent.meta['profile']='C'
        proposal=copy.deepcopy(parent);updated=copy.deepcopy(parent)
        before={'overall':{'rmse':50.,'mae':35.,'nasa_reference_sum':100.,'overestimate_p95':70.},
                'lifetime':{'0-50':{'rmse':20.,'overestimate_p95':40.}},'_near_envelope':{'rmse':22.,'overestimate_p95':44.}}
        after=copy.deepcopy(before);after['overall'].update(rmse=49.,mae=34.,nasa_reference_sum=90.,overestimate_p95=71.)
        after['lifetime']['0-50'].update(rmse=20.5,overestimate_p95=41.)
        origin=copy.deepcopy(before);origin['lifetime']['0-50'].update(rmse=31.,overestimate_p95=72.)
        flags={'DRIFTGUARD_C_EARLY_BOUNDED':'1','DRIFTGUARD_C_JOINT_REFRESH':'1','DRIFTGUARD_C_CONFIRMED_SHADOW':'1'}
        with patch.dict(os.environ,flags),patch('zhixun.contest_next_runtime.fit_bounded_boost',return_value=(updated,{})), \
             patch('zhixun.contest_next_runtime.measurements',return_value=({},after)):
            result,audit=end_c_candidate(proposal,before,parent,before,False,SimpleNamespace(x=x,y=y),None,float('inf'))
            ok,_=decision('C',origin,before['overall'],after['overall'],before,after)
        self.assertIs(result,updated);self.assertTrue(ok);self.assertEqual(audit['result'],'passed')

if __name__=='__main__':unittest.main()
