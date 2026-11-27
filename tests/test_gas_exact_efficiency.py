import copy,os,time,unittest
from unittest.mock import patch
import numpy as np
from zhixun.vendor.model import Model
from zhixun.data import Dataset
from zhixun.a_next_round import train_candidate
from zhixun.a_gas_runtime import fit_gas_head
from zhixun.stage_calibration import fit_gas_calibration,GAS_KEY
from zhixun.contest_next_runtime import candidate_for

class GasExactEfficiencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42);cls.x=rng.normal(size=(120,128));cls.y=np.tile(np.arange(6),20)
        cls.parent=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],cls.x,cls.y)
        cls.parent.meta['profile']='A'
    def compare(self,parent,x,y,index,env):
        data=Dataset(tuple(map(str,range(len(y)))),x,y,frozenset())
        old,losses,_=train_candidate(parent,data,index,time.monotonic()+100)
        if env=='1' or GAS_KEY in parent.meta:
            p=parent.meta.get(GAS_KEY,{'noise':.04,'share':.85,'toluene_penalty':1.})
            old,_=fit_gas_calibration(old,x,y,**{k:p[k] for k in ('noise','share','toluene_penalty')})
        with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':env}):
            new,newlosses,info=candidate_for('A',parent,data,index,time.monotonic()+100)
        self.assertEqual(old.meta,new.meta);self.assertEqual(losses,newlosses)
        for name in ('params','first','second'):
            for k,v in getattr(old,name).items():np.testing.assert_array_equal(v,getattr(new,name)[k])
        np.testing.assert_array_equal(old.predict(self.x),new.predict(self.x))
        return info
    def test_calibrated_all_round_epochs_preserve_every_model_value(self):
        for index in (1,4,10):
            with self.subTest(round=index):
                info=self.compare(self.parent,self.x,self.y,index,'1')
                self.assertEqual(info['gas_readout']['fit'],'deferred_to_gain_calibration')
    def test_original_path_unchanged(self):self.compare(self.parent,self.x,self.y,6,'0')
    def test_zero_noise_still_fits_new_readout(self):
        p=fit_gas_head(copy.deepcopy(self.parent),self.x,self.y)[0]
        p=fit_gas_calibration(p,self.x,self.y,noise=0.)[0]
        info=self.compare(p,self.x,self.y,4,'1');self.assertEqual(info['gas_readout']['fit'],'trained')
    def test_missing_class_retains_previous_readout(self):
        p=fit_gas_head(copy.deepcopy(self.parent),self.x,self.y)[0]
        p=fit_gas_calibration(p,self.x,self.y,noise=.04)[0]
        mask=self.y!=5;info=self.compare(p,self.x[mask],self.y[mask],2,'1')
        self.assertEqual(info['gas_readout']['fit'],'insufficient_class_support')
if __name__=='__main__':unittest.main()
