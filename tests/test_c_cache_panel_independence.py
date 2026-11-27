from pathlib import Path
import tempfile,time,unittest
from unittest.mock import patch
import numpy as np
from zhixun.vendor.model import Model
from zhixun.data import Dataset
from zhixun.c_generalization_runtime import complete_candidate
import zhixun.c_generalization_runtime as runtime

class CCachePanelIndependenceTests(unittest.TestCase):
    def test_changed_panel_reuses_fit_but_changed_train_or_parent_invalidates(self):
        rng=np.random.default_rng(16);x=rng.normal(size=(240,24));x[:,21]=0.;y=np.maximum(0,100+10*x[:,0])
        paths=[f'[["key","sensors"],["index",{i}]]' for i in range(21)]+[
          '[["key","settings"],["index",0]]','[["key","settings"],["index",1]]','[["key","settings"],["index",2]]']
        m=Model('regression',paths,[],x,y,hidden=8,seed=42,learning_rate=.001,batch_size=64);m.meta['profile']='C'
        data=Dataset(tuple(map(str,range(240))),x,y,frozenset())
        with tempfile.TemporaryDirectory() as tmp,patch.object(runtime,'fit_readout',wraps=runtime.fit_readout) as fit:
            kwargs=dict(state=Path(tmp),raw_sha='parent1')
            a,ra=complete_candidate(m,data,1,time.monotonic()+30,panel_revision='panel1',**kwargs)
            b,rb=complete_candidate(m,data,2,time.monotonic()+30,panel_revision='panel2',**kwargs)
            self.assertEqual(fit.call_count,1);self.assertTrue(rb['cache_hit'])
            self.assertEqual(rb['requested_panel_revision'],'panel2');self.assertTrue(rb['requires_current_panel_gate'])
            np.testing.assert_array_equal(a.predict(x),b.predict(x))
            # Cache entries contain no public-panel score or authorization.
            self.assertNotIn('eligible',rb);self.assertNotIn('adopted',rb)
            modified=Dataset(data.ids,x,y+1.,frozenset())
            _,rc=complete_candidate(m,modified,3,time.monotonic()+30,panel_revision='panel3',**kwargs)
            self.assertFalse(rc['cache_hit']);self.assertEqual(fit.call_count,2)
            kwargs['raw_sha']='parent2'
            _,rd=complete_candidate(m,modified,4,time.monotonic()+30,panel_revision='panel4',**kwargs)
            self.assertFalse(rd['cache_hit']);self.assertEqual(fit.call_count,3)
if __name__=='__main__':unittest.main()
