"""Fit an input-only near-failure detector; bound high-confidence lifetime corrections."""
import copy,base64,zlib,hashlib
import numpy as np
from zhixun.generalization_readout import KEY as READOUT_KEY,GeneralizationReadoutModel,features
from zhixun.c_risk_readout import fit_risk_readout
KEY='dg_c_failure_guard_v1';LIMIT=2*1024*1024
class FailureGuardModel(GeneralizationReadoutModel):
    def predict(self,x):
        base=GeneralizationReadoutModel.predict(self,x)
        if not len(base):return base
        p=self.meta[KEY];q=self.guard_booster.predict(features(self,x,self.meta[READOUT_KEY],base),num_threads=1)
        if q.shape!=base.shape or not np.isfinite(q).all() or np.any((q<0)|(q>1)):raise ValueError('Invalid C failure confidence')
        confidence=np.clip((q-p['threshold'])/(1-p['threshold']),0,1)
        return np.maximum(0.,base-p['strength']*confidence*np.maximum(base-40.,0))
def enable_failure_guard(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta.get('profile')!='C' or READOUT_KEY not in model.meta or not .5<=p['threshold']<1 or not 0<p['strength']<=.5 or len(p['state'])>LIMIT:raise ValueError('Invalid C failure guard')
    decoder=zlib.decompressobj();native=decoder.decompress(base64.b64decode(p['state'],validate=True),LIMIT+1)
    if len(native)>LIMIT or not decoder.eof or decoder.unused_data or hashlib.sha256(native).hexdigest()!=p['sha256']:raise ValueError('Invalid C guard state')
    import lightgbm as lgb
    booster=lgb.Booster(model_str=native.decode())
    base=GeneralizationReadoutModel.predict(model,np.zeros((1,len(model.mean))))
    if booster.num_feature()!=features(model,np.zeros((1,len(model.mean))),model.meta[READOUT_KEY],base).shape[1] or not 1<=booster.num_trees()<=160:raise ValueError('Invalid C guard architecture')
    model.guard_booster=booster;model.__class__=FailureGuardModel;return model
def fit_failure_guard(parent,x,y,groups,*,threshold=.9,strength=.25):
    if KEY in parent.meta or threshold not in (.75,.9,.97) or strength not in (.1,.25) or y.shape!=(len(x),):raise ValueError('Invalid C guard fitting')
    model,readout=fit_risk_readout(parent,x,y,groups,asymmetry=0.,balanced=False)
    base=model.predict(x);z=features(model,x,model.meta[READOUT_KEY],base)
    import lightgbm as lgb
    settings={'objective':'binary','verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,'force_col_wise':True,'num_leaves':15,'max_depth':6,'min_data_in_leaf':150,'learning_rate':.04,'lambda_l2':40.,'max_bin':127}
    booster=lgb.train(settings,lgb.Dataset(z,label=(y<50).astype(int)),num_boost_round=160)
    native=booster.model_to_string().encode()
    if len(native)>LIMIT:raise ValueError('C failure guard exceeds budget')
    model.meta[KEY]={'threshold':threshold,'strength':strength,'state':base64.b64encode(zlib.compress(native)).decode(),'sha256':hashlib.sha256(native).hexdigest(),'true_failure_threshold':50.}
    return enable_failure_guard(model),{'strategy':'deployed_loss_readout_plus_input_only_failure_guard','threshold':threshold,'strength':strength,'fit_rows':len(y),'near_support':int(np.sum(y<50)),'seed':42,'readout':readout,'native_parameters_scaler_adam_preserved':True}
