"""SDK prediction path with head-dependent imports and the unchanged model contract."""
import os
from pathlib import Path
import numpy as np
from zhixun.vendor.model import Model
from zhixun.vendor.data import flatten
_MODELS={}

def load_prediction_model(path):
    m=Model.load(path)
    if 'a_gas_head' in m.meta:
        from zhixun.a_gas_runtime import enable_gas_head
        m=enable_gas_head(m)
    if 'c_bounded_boost' in m.meta:
        from zhixun.c_boost_runtime import enable_bounded_boost
        m=enable_bounded_boost(m)
    if 'dg_stage_floor_head_v1' in m.meta:
        from zhixun.phase2_models import enable_stage_head
        m=enable_stage_head(m)
    if 'dg_gas_stage_calibration_v1' in m.meta or 'dg_bearing_safety_v1' in m.meta:
        from zhixun.stage_calibration import enable_calibration
        m=enable_calibration(m)
    if 'dg_generalization_readout_v3' in m.meta:
        from zhixun.generalization_readout import enable_readout
        m=enable_readout(m)
    return m

def predict(sample,model_dir):
    base=Path(model_dir).resolve();file=Path(os.environ.get('CONTEST_ARTIFACT_PATH',str(base/'checkpoint.npz')));path=file.resolve()
    if file.is_symlink() or not path.is_relative_to(base):raise ValueError('Selected checkpoint must be inside the model directory')
    if path not in _MODELS:_MODELS[path]=load_prediction_model(path)
    model=_MODELS[path]
    if sample.task!=model.meta['task']:raise ValueError('Prediction task differs from the checkpoint')
    paths,values=flatten(sample.inputs)
    if paths!=model.meta['paths']:raise ValueError('Prediction features differ from the checkpoint')
    output=model.predict(np.asarray([values],dtype=np.float64))[0]
    if sample.task=='regression':return {'value':float(output)}
    labels=model.meta['classes'];maximum=output.max()
    if np.count_nonzero(output==maximum)>1:output[int(np.argmax(output))]=np.nextafter(maximum,1.)
    return [{'label':label,'score':float(value)} for label,value in zip(labels,output,strict=True)]
