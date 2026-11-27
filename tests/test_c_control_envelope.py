import copy
import os
import unittest
from unittest.mock import patch
from zhixun.contest_next_runtime import decision

class ControlEnvelopeTests(unittest.TestCase):
    def test_nasa_tradeoff_needs_same_panel_control_and_keeps_parent_near_guard(self):
        near={'rows':50,'rmse':22.,'overestimate_p95':58.}
        before={'overall':{'rmse':48.2,'mae':34.,'nasa_reference_sum':1.8e9},'lifetime':{'0-50':near},
                'conditions':{'0':{'rmse':48.2}},'long_life':{'rmse':90.}}
        after=copy.deepcopy(before);after['overall'].update(rmse=47.7,mae=33.5,nasa_reference_sum=2.3e9)
        after['lifetime']['0-50'].update(rmse=20.5,overestimate_p95=56.)
        after['conditions']['0']['rmse']=47.7;after['long_life']['rmse']=89.
        origin=copy.deepcopy(before);origin['overall'].update(rmse=53.,mae=39.,nasa_reference_sum=5.8e9)
        with patch.dict(os.environ,{'DRIFTGUARD_C_GENERALIZATION_READOUT':'1','DRIFTGUARD_C_EARLY_BOUNDED':'0'}):
            a,why=decision('C',origin,{}, {},before,after)
            self.assertFalse(a);self.assertIn('nasa_not_worse_vs_parent',why)
            control=copy.deepcopy(origin);control['overall']['nasa_reference_sum']=3.e9
            after['_same_panel_control']=control
            a,why=decision('C',origin,{}, {},before,after);self.assertTrue(a,why)
            after['lifetime']['0-50']['rmse']=23.
            a,why=decision('C',origin,{}, {},before,after)
            self.assertFalse(a);self.assertIn('near_parent_rmse',why)
            after['lifetime']['0-50']['rmse']=20.5;after['overall']['nasa_reference_sum']=3.1e9
            a,why=decision('C',origin,{}, {},before,after)
            self.assertFalse(a);self.assertIn('nasa_within_original_strategy_control',why)
