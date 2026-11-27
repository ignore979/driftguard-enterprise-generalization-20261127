import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

class InterruptedPublicationTest(unittest.TestCase):
    def test_interrupted_sdk_journal_keeps_crashed_state(self):
        path=Path(__file__).resolve().parents[1]/'scripts/publish_enterprise_runs.py'
        spec=importlib.util.spec_from_file_location('phase2_publication',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);arm=root/'artifacts/test/B-test';arm.mkdir(parents=True)
            result={'status':'interrupted','publish_configuration':{'task':'B','status':'interrupted'},
                    'publish_metrics':[{'step':1,'metrics':{'execution/completed':0}}]}
            (arm/'result.json').write_text(json.dumps(result),encoding='utf-8')
            with patch.object(module,'ROOT',root),patch.object(module.swanlab,'init'),\
                 patch.object(module.swanlab,'log') as log,patch.object(module.swanlab,'finish') as finish:
                module.materialize(arm)
            finish.assert_called_once_with(state='crashed')
            log.assert_called_once_with({'execution/completed':0},step=1)
            self.assertEqual(json.loads((arm/'history.jsonl').read_text()),result['publish_metrics'][0])
