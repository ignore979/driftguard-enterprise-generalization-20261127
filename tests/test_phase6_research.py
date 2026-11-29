import copy,tempfile,unittest
from pathlib import Path
import numpy as np
from zhixun.vendor.model import Model
from zhixun.a_gas_runtime import enable_gas_head
from zhixun.stage_calibration import fit_gas_calibration,enable_calibration
from zhixun.gas_gain_scheme import fit_gain_scheme
from zhixun.gas_tangent_readout import fit_tangent
from zhixun.gas_kernel_readout import fit_kernel,enable_kernel,KEY as KERNEL_KEY
from zhixun.gas_lda_readout import fit_lda
from zhixun.gas_confidence_router import fit_router,enable_router
from zhixun.gas_replay_memory import fit_memory,restore_memory,KEY as MEMORY_KEY

class Phase6GasContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=np.random.default_rng(94).normal(2,1,(120,128));cls.y=np.tile(np.arange(6),20)
        m=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],cls.x,cls.y,hidden=8);m.meta['profile']='A';m.fit(cls.x,cls.y,1)
        cls.parent=fit_gas_calibration(m,cls.x,cls.y,noise=.04,share=.85,toluene_penalty=1.)[0]
    def test_tangent_zero_is_exact_group16_ablation(self):
        a=fit_tangent(self.parent,self.x,self.y,strength=0)[0];b=fit_gain_scheme(self.parent,self.x,self.y,noise=.02,group_size=16)[0]
        np.testing.assert_array_equal(a.predict(self.x),b.predict(self.x))
    def test_research_heads_preserve_native_parameters_optimizer_and_parent(self):
        before=copy.deepcopy(self.parent)
        fits=[lambda:fit_tangent(self.parent,self.x,self.y),lambda:fit_kernel(self.parent,self.x,self.y,gamma=.5,ridge=.003),lambda:fit_lda(self.parent,self.x,self.y),lambda:fit_router(self.parent,self.x,self.y),lambda:fit_memory(self.parent,self.x,self.y)]
        for fit in fits:
            m,_=fit()
            for field in ('params','first','second'):
                for name,value in getattr(before,field).items():
                    np.testing.assert_array_equal(value,getattr(m,field)[name]);np.testing.assert_array_equal(value,getattr(self.parent,field)[name])
            np.testing.assert_array_equal(self.parent.predict(self.x),before.predict(self.x));np.testing.assert_array_equal(m.mean,self.parent.mean);np.testing.assert_array_equal(m.scale,self.parent.scale)
    def test_checkpoint_roundtrip_and_finite_extreme_input(self):
        for fit,enable in [(fit_tangent,lambda m:m),(lambda p,x,y:fit_kernel(p,x,y,gamma=.5,ridge=.003),enable_kernel),(fit_lda,lambda m:m),(fit_router,enable_router),(fit_memory,lambda m:m)]:
            m,_=fit(self.parent,self.x,self.y)
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'checkpoint.npz';m.save(p);restored=enable(enable_calibration(enable_gas_head(Model.load(p))))
                np.testing.assert_array_equal(m.predict(self.x),restored.predict(self.x))
                z=restored.predict(self.x*1e100);self.assertTrue(np.isfinite(z).all());np.testing.assert_allclose(z.sum(axis=1),1)
    def test_memory_same_rows_are_deduplicated_and_size_bounded(self):
        first,_=fit_memory(self.parent,self.x,self.y,per_class=8);second,info=fit_memory(first,self.x,self.y,per_class=8)
        self.assertEqual(info['unique_fit_rows'],len(self.y));self.assertLessEqual(info['saved_memory_rows'],48)
        np.testing.assert_array_equal(first.predict(self.x),second.predict(self.x))
    def test_mismatched_memory_contract_or_tampered_values_fail(self):
        m,_=fit_memory(self.parent,self.x,self.y,per_class=8)
        bad=copy.deepcopy(m);bad.meta[MEMORY_KEY]['x'][0][0]+=1
        with self.assertRaises(ValueError):restore_memory(bad)
        bad=copy.deepcopy(m);bad.meta['paths'][0]='other'
        with self.assertRaises(ValueError):restore_memory(bad)
    def test_malformed_kernel_rejected_and_fit_defaults_work(self):
        m,_=fit_kernel(self.parent,self.x,self.y)
        m.meta[KERNEL_KEY]['coefficients']=[[1.]]
        with self.assertRaises(ValueError):enable_kernel(m)
    def test_incomplete_real_classes_rejected_for_tangent(self):
        mask=self.y!=5
        with self.assertRaises(ValueError):fit_tangent(self.parent,self.x[mask],self.y[mask])

class Phase6CheckpointEvidenceTests(unittest.TestCase):
    def test_saved_regression_candidates_restore_and_reject_tampering(self):
        from zhixun.contest_next_runtime import load_model
        from zhixun.b_interval_readout import enable_interval,KEY as IK
        from zhixun.b_monotone_readout import enable_monotone,KEY as MK
        from zhixun.c_deployed_failure_guard import enable_failure_guard,KEY as FK
        from zhixun.c_condition_mix import enable_condition_mix,KEY as CK
        root=Path(__file__).resolve().parents[1]
        patterns=[('b-study-interval-*','B-interval-share0.25-balancedFalse',enable_interval,IK),('b-study-monotone-*','B-monotone-share0.25-balancedFalse',enable_monotone,MK),('c-study-failure-guard-*','C-failure-guard-t0.75-s0.1-fixed-public',enable_failure_guard,FK),('c-study-condition-mixture-*','C-mixture0-fixed-public',enable_condition_mix,CK)]
        found=0
        for pattern,arm,enable,key in patterns:
            folders=sorted((root/'artifacts').glob(pattern))
            if not folders:continue
            path=folders[-1]/arm/'checkpoint.npz'
            if not path.exists():continue
            found+=1;m=enable(load_model(path));x=np.zeros((3,len(m.mean)));self.assertTrue(np.isfinite(m.predict(x)).all())
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'checkpoint.npz';m.save(p);q=enable(load_model(p));np.testing.assert_array_equal(m.predict(x),q.predict(x))
            bad=copy.deepcopy(load_model(path))
            if key==CK:bad.meta[key]['weights']['0']=float('nan')
            else:bad.meta[key]['sha256']='0'*64
            with self.assertRaises(ValueError):enable(bad)
        if not found:self.skipTest('Local experiment checkpoints excluded from source-only checkout')
