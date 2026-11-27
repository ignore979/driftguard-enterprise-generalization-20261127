"""Unit-only aggregate fixtures; not substituted for platform per-class counts."""
import copy,os,unittest
from unittest.mock import patch
from zhixun.contest_next_runtime import decision
class AGatePriorityTests(unittest.TestCase):
    def setUp(self):
        self.old={'Ethanol':{'support':100,'precision':.7,'recall':.7,'f1':.7},
           'Toluene':{'support':100,'precision':1.,'recall':1.,'f1':1.},'_trained_readout_present':True}
        self.new=copy.deepcopy(self.old);self.new['Ethanol'].update(precision=.65,recall=.65,f1=.65)
        self.new['Toluene'].update(precision=.8,recall=1.,f1=8/9)
        self.before={'macro_f1':.75,'accuracy':.75};self.after={'macro_f1':.89,'accuracy':.9}
    def evaluate(self,flag,after=None,new=None):
        with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1','DRIFTGUARD_A_CLASS_RISK_VETO':flag}):
            return decision('A',{},self.before,after or self.after,self.old,new or self.new)
    def test_explicit_legacy_class_veto_reproduces_old_rejection(self):
        allowed,reasons=self.evaluate('1');self.assertFalse(allowed);self.assertIn('toluene_precision_regressed',reasons)
    def test_main_metric_and_accuracy_take_priority_in_gatefix_mode(self):
        allowed,reasons=self.evaluate('0');self.assertTrue(allowed);self.assertEqual(reasons,[])
    def test_main_metric_and_accuracy_constraints_still_apply(self):
        for after in ({'macro_f1':.74,'accuracy':.9},{'macro_f1':.89,'accuracy':.74}):
            with self.subTest(after=after):self.assertFalse(self.evaluate('0',after=after)[0])
    def test_previously_detected_class_may_not_collapse(self):
        collapsed=copy.deepcopy(self.new);collapsed['Ethanol'].update(precision=0.,recall=0.,f1=0.)
        allowed,reasons=self.evaluate('0',after={'macro_f1':.79,'accuracy':.8},new=collapsed)
        self.assertFalse(allowed);self.assertIn('collapse',' '.join(reasons))
if __name__=='__main__':unittest.main()
