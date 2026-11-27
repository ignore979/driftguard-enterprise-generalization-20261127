import copy,json,os,unittest
from unittest.mock import patch
from zhixun.policy_context import compact_messages,compact_payload
from zhixun.c_trio_protocol import select_messages,C_SELECTION_SYSTEM
class PolicyContextTests(unittest.TestCase):
    def setUp(self):
        self.p={'dataset':'C','round':10,'parent':{'rmse':50.0000000001},'candidate':{'rmse':50.0000000002},
          'eligible':False,'host_vote':'reject','violations':['NASA'],'history':[{'round':i} for i in range(3)],
          'risk_reference':{'definition':'long explanation','tradeoff':'long tradeoff','control_nasa':123456789123.456}}
    def test_idempotence_gate_authority_and_no_mutation(self):
        old=copy.deepcopy(self.p);p=compact_payload(self.p);self.assertEqual(old,self.p)
        self.assertEqual(p,compact_payload(p));self.assertFalse(p['eligible']);self.assertEqual(p['host_vote'],'reject')
        self.assertEqual(p['parent']['rmse'],p['candidate']['rmse']);self.assertEqual(p['violations'],['NASA'])
    def test_default_prompt_kept_and_compact_is_explicit(self):
        with patch.dict(os.environ,{'DRIFTGUARD_COMPACT_POLICY_CONTEXT':'0'}):
            self.assertEqual(select_messages(self.p)[0]['content'],C_SELECTION_SYSTEM)
        with patch.dict(os.environ,{'DRIFTGUARD_COMPACT_POLICY_CONTEXT':'1'}):
            self.assertEqual(select_messages(self.p),compact_messages(self.p))
    def test_nonfinite_display_metric_rejected(self):
        self.p['candidate']['rmse']=float('nan')
        with self.assertRaises(ValueError):compact_payload(self.p)
if __name__=='__main__':unittest.main()
