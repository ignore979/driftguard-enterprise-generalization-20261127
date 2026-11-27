import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

class StateReceiptTests(unittest.TestCase):
    def test_resume_rejects_changed_acknowledged_state(self):
        source=Path(__file__).resolve().parents[1]/'scripts/run_next_sdk.py'
        spec=importlib.util.spec_from_file_location('phase3_sdk_receipt',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);arm=root/'artifacts/c-study-sdk-receipt/C-fixture';arm.mkdir(parents=True)
            state=arm/'r01/mounted-state';state.mkdir(parents=True);file=state/'audit.json';file.write_text('{}')
            files=[{'path':'audit.json','sha256':'sha256:'+hashlib.sha256(file.read_bytes()).hexdigest(),'size_bytes':file.stat().st_size}]
            confirmed='sha256:'+hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
            registration={'task':'C','local_host_mode':'fixture','request_rounds':2,'official_data_hashes':{},'sdk_entry_sha':'same'}
            row={'round':1,'select':'parent','selected_artifact_id':'confirmed-parent','confirmed_state_sha256':confirmed,
                 'sampler_call':{'status':'completed'}}
            (arm/'result.json').write_text(json.dumps({'status':'interrupted','publish_configuration':registration,'rounds':[row]}))
            with patch.object(module,'ROOT',root):
                result=module.resume_from(arm,registration,root/'official.npz',{})
                self.assertEqual(result[-1],confirmed)
                file.write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError,'acknowledged digest'):
                    module.resume_from(arm,registration,root/'official.npz',{})
