import tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from zhixun.a_readout_memory import merge_training,remember_training,replay_candidate
from zhixun.a_next_round import train_candidate
from zhixun.contest_next_runtime import candidate_for
from zhixun.vendor.model import Model
from zhixun.data import Dataset
class AReadoutMemoryTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(42).normal(size=(120,128));self.y=np.tile(np.arange(6),20)
        self.data=Dataset(tuple(f'a{i}' for i in range(120)),self.x,self.y,frozenset())
        self.model=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],self.x,self.y)
        self.model.meta['profile']='A'
    def test_identical_projection_is_exact_noop(self):
        pooled,memory,info=merge_training(self.data,self.data)
        self.assertIs(pooled,self.data);self.assertEqual(info['replayed_past_rows'],0)
        a,_,_=train_candidate(self.model,self.data,4,time.monotonic()+30)
        b,_,_=replay_candidate(self.model,self.data,pooled,4,time.monotonic()+30)
        self.assertEqual(a.meta,b.meta);np.testing.assert_array_equal(a.predict(self.x),b.predict(self.x))
    def test_validation_excluded_and_current_overlap_rejected(self):
        first=Dataset(self.data.ids[:60],self.x[:60],self.y[:60],frozenset())
        second=Dataset(self.data.ids[60:],self.x[60:],self.y[60:],frozenset())
        pooled,_,_=merge_training(second,first,forbidden_ids=(first.ids[0],))
        self.assertNotIn(first.ids[0],pooled.ids)
        with self.assertRaises(ValueError):merge_training(first,forbidden_ids=(first.ids[0],))
    def test_balanced_storage_cap_and_duplicate_data_integrity(self):
        pooled,memory,_=merge_training(self.data,cap=24)
        self.assertEqual(len(pooled.ids),120);self.assertEqual(len(memory.ids),24)
        np.testing.assert_array_equal(np.bincount(memory.y,minlength=6),np.full(6,4))
        bad=Dataset(self.data.ids,self.x+1,self.y,frozenset())
        with self.assertRaises(ValueError):merge_training(self.data,bad)
    def test_persistent_roundtrip_and_corruption_falls_back_to_current(self):
        first=Dataset(self.data.ids[:60],self.x[:60],self.y[:60],frozenset());second=Dataset(self.data.ids[60:],self.x[60:],self.y[60:],frozenset())
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp);remember_training(state,self.model,first,())
            pooled,info=remember_training(state,self.model,second,())
            self.assertEqual(len(pooled.ids),120);self.assertEqual(info['replayed_past_rows'],60)
            (state/'a-readout-training-memory/training.npz').write_bytes(b'corrupt')
            pooled,info=remember_training(state,self.model,second,())
            self.assertIs(pooled,second);self.assertEqual(info['cache_recovery'],'ValueError')
    def test_native_adam_uses_current_only_when_readout_replays(self):
        current=Dataset(self.data.ids[:60],self.x[:60],self.y[:60],frozenset())
        import os
        with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'0'}):
            baseline,_,_=train_candidate(self.model,current,1,time.monotonic()+30)
            replay,_,_=candidate_for('A',self.model,current,1,time.monotonic()+30,readout_training=self.data)
        for part in ('params','first','second'):
            for n,a in getattr(baseline,part).items():np.testing.assert_array_equal(a,getattr(replay,part)[n])
        self.assertEqual(replay.meta['a_gas_head']['scheme'],'relative_shape_class_balanced_ridge')
    def test_revised_projection_discards_stale_memory_without_failing_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp);remember_training(state,self.model,self.data,())
            revised=Dataset(self.data.ids,self.x+1.,self.y,frozenset())
            pooled,info=remember_training(state,self.model,revised,())
            self.assertIs(pooled,revised);self.assertEqual(info['cache_recovery'],'ValueError_changed_training_projection')
if __name__=='__main__':unittest.main()
