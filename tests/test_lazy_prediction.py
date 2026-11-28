import json,os,subprocess,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from zhixun.contest_next_runtime import load_model,predict as legacy_predict
from zhixun.prediction_runtime import load_prediction_model,predict
R=Path(__file__).resolve().parents[1]
CPS={'A':'a-study-sdk-20261126T144653-87f1/A-docker-fixture','B':'b-study-sdk-20261126T144703-0a91/B-docker-fixture','C':'c-study-sdk-20261126T144713-2d80/C-docker-fixture'}
class LazyPredictionTests(unittest.TestCase):
 def test_describe_import_does_not_load_numpy_or_training(self):
  script='import sys,contest_submission; assert "numpy" not in sys.modules; assert "zhixun.contest_next_runtime" not in sys.modules; assert callable(contest_submission.train) and callable(contest_submission.predict); print("OK")'
  self.assertEqual(subprocess.check_output([sys.executable,'-B','-c',script],cwd=R,text=True).strip(),'OK')
 def test_real_ABC_checkpoints_retain_predictions(self):
  for t,rel in CPS.items():
   with self.subTest(task=t):
    p=R/'artifacts'/rel/'checkpoint.npz';old=load_model(p);new=load_prediction_model(p)
    with (R/f'data/{t}/validation.jsonl').open(encoding='utf-8') as stream:raw=json.loads(next(stream))
    s=SimpleNamespace(task=old.meta['task'],inputs=raw['inputs'])
    with patch.dict(os.environ,{'CONTEST_ARTIFACT_PATH':str(p)}):self.assertEqual(predict(s,p.parent),legacy_predict(s,p.parent))
    rng=np.random.default_rng(42);x=old.mean+rng.normal(size=(41,len(old.mean)))*old.scale
    np.testing.assert_array_equal(old.predict(x),new.predict(x))
 def test_model_cannot_escape_selected_directory(self):
  p=R/'artifacts'/CPS['A']/'checkpoint.npz'
  with patch.dict(os.environ,{'CONTEST_ARTIFACT_PATH':str(p)}):
   with self.assertRaises(ValueError):predict(SimpleNamespace(task='classification',inputs={}),R/'data/A')
