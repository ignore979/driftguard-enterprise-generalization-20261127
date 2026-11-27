import copy
import os
import unittest
from unittest.mock import patch
from zhixun.contest_next_runtime import decision

class GasMigrationGateTests(unittest.TestCase):
    def test_missing_class_recovery_is_not_vetoed_by_static_parent_precision(self):
        old={'Toluene':{'support':5,'precision':1.,'recall':1.,'f1':1.},
             'Ethanol':{'support':100,'precision':.9,'recall':.9,'f1':.9},
             'Acetaldehyde':{'support':100,'precision':0.,'recall':0.,'f1':0.},'_trained_readout_present':False}
        new=copy.deepcopy(old);new['Toluene'].update(precision=.42,f1=.59)
        new['Acetaldehyde'].update(precision=.9,recall=1.,f1=.94);new['_trained_readout_present']=True
        with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1'}):
            ok,_=decision('A',{}, {'macro_f1':.71,'accuracy':.88},{'macro_f1':.89,'accuracy':.96},old,new)
        self.assertTrue(ok)
        old['_trained_readout_present']=True
        with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1'}):
            ok,why=decision('A',{}, {'macro_f1':.71,'accuracy':.88},{'macro_f1':.89,'accuracy':.96},old,new)
        self.assertFalse(ok);self.assertIn('toluene_precision_regressed',why)

if __name__=='__main__':unittest.main()
