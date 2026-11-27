import copy
import os
from unittest.mock import patch
import unittest
from zhixun.contest_next_runtime import decision

class EarlyCPolicyTests(unittest.TestCase):
    def test_early_policy_rejects_worse_parent_nasa_even_below_origin(self):
        detail={'overall':{'rows':100,'rmse':50.,'mae':35.,'nasa_reference_sum':100.,'overestimate_p95':70.},
                'lifetime':{'0-50':{'rows':20,'rmse':20.,'overestimate_p95':40.}},
                'conditions':{'0':{'rows':50,'rmse':48.},'10':{'rows':50,'rmse':52.}}}
        origin=copy.deepcopy(detail);origin['overall']['nasa_reference_sum']=200.
        after=copy.deepcopy(detail);after['overall'].update(rmse=49.,nasa_reference_sum=110.)
        with patch.dict(os.environ,{'DRIFTGUARD_C_EARLY_BOUNDED':'1'}):
            passed,why=decision('C',origin,detail['overall'],after['overall'],detail,after)
        self.assertFalse(passed);self.assertIn('nasa_not_worse_vs_parent',why)

    def test_early_policy_protects_worst_condition(self):
        detail={'overall':{'rows':100,'rmse':50.,'mae':35.,'nasa_reference_sum':100.,'overestimate_p95':70.},
                'lifetime':{'0-50':{'rows':20,'rmse':20.,'overestimate_p95':40.}},
                'conditions':{'0':{'rows':50,'rmse':48.},'10':{'rows':50,'rmse':52.}}}
        after=copy.deepcopy(detail);after['overall']['rmse']=49.;after['conditions']['10']['rmse']=52.4
        with patch.dict(os.environ,{'DRIFTGUARD_C_EARLY_BOUNDED':'1'}):
            passed,why=decision('C',detail,detail['overall'],after['overall'],detail,after)
        self.assertFalse(passed);self.assertIn('worst_condition_rmse_not_worse',why)

if __name__=='__main__':unittest.main()
