import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from zhixun.vendor.model import Model
from zhixun.data import Dataset,digest
from zhixun.c_model import c_metrics
from zhixun.c_shadow import continuation

class ConfirmedSearchStateTests(unittest.TestCase):
    def test_saved_state_is_hashed_and_invalid_state_recovers_primary_prefix(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(60,2));y=np.linspace(1,120,60)
        parent=Model('regression',['a','b'],[],x[:40],y[:40]);parent.meta['profile']='C'
        tr=Dataset(tuple(map(str,range(40))),x[:40],y[:40],frozenset())
        va=Dataset(tuple(map(str,range(40,60))),x[40:],y[40:],frozenset())
        def measure(task,model,data):
            p=model.predict(data.x);v=c_metrics(p,data.y);mask=data.y<50
            return v,{'overall':v,'lifetime':{'0-50':c_metrics(p[mask],data.y[mask]) if mask.any() else None}}
        proposed=copy.deepcopy(parent);proposed.params['b2'][0]+=.2
        with tempfile.TemporaryDirectory() as d, \
             patch('zhixun.c_shadow.continue_c',return_value=(proposed,[],{})) as fit, \
             patch('zhixun.c_shadow.promote_c',return_value={'pass':True,'checks':{'test':True}}):
            state=Path(d)
            result,_,audit=continuation(parent,tr,va,state,1,float('inf'),'panel-a',measure)
            file=state/'c-confirmed-search/checkpoint.npz';receipt=state/'c-confirmed-search/receipt.json'
            record=json.loads(receipt.read_text(encoding='utf-8'))
            self.assertEqual(record['checkpoint_sha256'],digest(file))
            np.testing.assert_array_equal(fit.call_args.args[1],tr.x)
            self.assertTrue(audit['search_is_not_deployed'])
            record['checkpoint_sha256']='0'*64;receipt.write_text(json.dumps(record),encoding='utf-8')
            _,_,audit=continuation(parent,tr,va,state,2,float('inf'),'panel-a',measure)
            self.assertEqual(audit['search_state_recovery'],'ValueError')
            for k in parent.params:np.testing.assert_array_equal(fit.call_args.args[0].params[k],parent.params[k])

if __name__=='__main__':unittest.main()
