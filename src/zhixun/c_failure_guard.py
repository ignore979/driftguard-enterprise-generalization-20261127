"""Train-only failure probability used solely for bounded downward RUL correction."""
import base64,copy,hashlib,zlib
import numpy as np
from zhixun.generalization_readout import GeneralizationReadoutModel,features,base_predict,KEY as READOUT
KEY='dg_c_failure_guard_v4'
LIMIT=2*1024*1024
def risk_features(model,x):
    base=base_predict(model,x)
    return features(model,x,model.meta[READOUT],base)
class FailureGuardModel(GeneralizationReadoutModel):
    def predict(self,x):
        raw=GeneralizationReadoutModel.predict(self,x)
        if not len(raw):return raw
        p=self.meta[KEY];q=self.failure_guard.predict(risk_features(self,x),num_threads=1)
        if not np.isfinite(q).all() or np.any((q<0)|(q>1)):raise ValueError('Invalid failure probability')
        risk=np.clip((q-p['threshold'])/(1-p['threshold']),0,1)
        return np.maximum(0.,raw-p['strength']*risk*np.maximum(raw-50.,0))
def enable_failure_guard(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta['profile']!='C' or READOUT not in model.meta or not 0<p['threshold']<1 or not 0<p['strength']<=1:
        raise ValueError('Invalid C failure guard')
    if not isinstance(p['state'],str) or len(p['state'])>LIMIT:raise ValueError('Failure state too large')
    d=zlib.decompressobj();native=d.decompress(base64.b64decode(p['state'],validate=True),LIMIT+1)
    if len(native)>LIMIT or not d.eof or d.unused_data or hashlib.sha256(native).hexdigest()!=p['sha256']:
        raise ValueError('Failure state digest mismatch')
    import lightgbm as lgb
    model.failure_guard=lgb.Booster(model_str=native.decode())
    if model.failure_guard.num_feature()!=risk_features(model,np.zeros((1,len(model.mean)))).shape[1] or not 1<=model.failure_guard.num_trees()<=100:
        raise ValueError('Failure guard architecture mismatch')
    model.__class__=FailureGuardModel
    return model
def fit_failure_guard(parent,x,y):
    if READOUT not in parent.meta or parent.meta['profile']!='C' or KEY in parent.meta:
        raise ValueError('Failure guard needs one confirmed C readout')
    import lightgbm as lgb
    label=(y<50).astype(float)
    if not label.any() or label.all():raise ValueError('Both failure states required')
    booster=lgb.train({'objective':'binary','verbosity':-1,'seed':43,'num_threads':1,'deterministic':True,
        'force_col_wise':True,'num_leaves':15,'max_depth':5,'learning_rate':.05,'lambda_l2':50.,
        'min_data_in_leaf':150,'max_bin':127},lgb.Dataset(risk_features(parent,x),label=label),num_boost_round=80)
    native=booster.model_to_string().encode();model=copy.deepcopy(parent)
    model.meta[KEY]={'threshold':.95,'strength':.5,'state':base64.b64encode(zlib.compress(native)).decode(),
                     'sha256':hashlib.sha256(native).hexdigest(),'seed':43}
    return enable_failure_guard(model),{'trees':booster.num_trees(),'fit_rows':len(y),'positive_rows':int(label.sum()),
       'seed':43,'target':'RUL<50','training_only':True,'downward_correction_only':True}
