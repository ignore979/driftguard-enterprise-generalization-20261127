"""Train-only monotone amplitude prior for unseen-bearing residual generalization."""
import base64,copy,hashlib,zlib
import numpy as np
from zhixun.generalization_readout import base_predict,KEY as REGRESSION_KEY
from zhixun.stage_calibration import BearingSafetyModel
KEY='dg_b_monotone_v1';LIMIT=3*1024*1024
def features(model,x,p,base):return np.ascontiguousarray(np.column_stack((np.arcsinh(x/np.asarray(p['scale'])),base/model.meta['target_scale'])),dtype=np.float32)
def correction(base,raw,p):
    delta=raw-base
    if p['guard_near']:delta=np.where(delta>0,delta*np.clip((base-100)/300,0,1),delta)
    return np.maximum(0.,base+p['share']*delta)
class MonotoneBearingModel(BearingSafetyModel):
    def predict(self,x):
        base=base_predict(self,x)
        if not len(base):return base
        p=self.meta[KEY];raw=self.monotone_booster.predict(features(self,x,p,base),num_threads=1)
        if raw.shape!=base.shape or not np.isfinite(raw).all():raise ValueError('Invalid monotone RUL output')
        return correction(base,raw,p)
def enable_monotone(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY];scale=np.asarray(p['scale'])
    if model.meta.get('profile')!='B' or REGRESSION_KEY in model.meta or scale.shape!=model.mean.shape or not np.isfinite(scale).all() or np.any(scale<1e-8) or not 0<p['share']<=1 or len(p['state'])>LIMIT:raise ValueError('Invalid monotone RUL settings')
    decoder=zlib.decompressobj();native=decoder.decompress(base64.b64decode(p['state'],validate=True),LIMIT+1)
    if len(native)>LIMIT or not decoder.eof or decoder.unused_data or hashlib.sha256(native).hexdigest()!=p['sha256']:raise ValueError('Invalid monotone state')
    import lightgbm as lgb
    booster=lgb.Booster(model_str=native.decode())
    if booster.num_feature()!=len(model.mean)+1 or not 1<=booster.num_trees()<=200:raise ValueError('Invalid monotone architecture')
    model.monotone_booster=booster;model.__class__=MonotoneBearingModel;return model
def fit_monotone(parent,x,y,groups,*,share=.5,balanced=False):
    if parent.meta.get('profile')!='B' or KEY in parent.meta or REGRESSION_KEY in parent.meta or x.shape!=(len(y),len(parent.mean)) or len(groups)!=len(y) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y<0):raise ValueError('Invalid monotone training')
    keys=('band1_energy','band2_energy','band3_energy','mean_abs','peak_to_peak','rms')
    constraints=[-1 if any(k in path for k in keys) else 0 for path in parent.meta['paths']]+[1]
    p={'scale':np.maximum(np.median(np.abs(x),axis=0),1e-8).tolist(),'share':share,'guard_near':True,'constraints':constraints}
    weights=np.ones(len(y))
    if balanced:
        _,ix,count=np.unique(groups,return_inverse=True,return_counts=True);weights=.25+.75*len(y)/(len(count)*count[ix])
    import lightgbm as lgb
    settings={'objective':'regression','verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,'force_col_wise':True,'num_leaves':15,'max_depth':6,'min_data_in_leaf':120,'learning_rate':.04,'lambda_l2':100.,'max_bin':63,'monotone_constraints':constraints}
    booster=lgb.train(settings,lgb.Dataset(features(parent,x,p,parent.predict(x)),label=y,weight=weights),num_boost_round=200)
    native=booster.model_to_string().encode()
    if len(native)>LIMIT:raise ValueError('Monotone state budget exceeded')
    p.update(state=base64.b64encode(zlib.compress(native)).decode(),sha256=hashlib.sha256(native).hexdigest())
    model=copy.deepcopy(parent);model.meta[KEY]=p
    return enable_monotone(model),{'strategy':'monotone_amplitude_asinh_direct_RUL','balanced':balanced,'share':share,'guard_near':True,'fit_rows':len(y),'seed':42,'trees':booster.num_trees(),'constrained_features':sum(v!=0 for v in constraints),'native_parameters_scaler_adam_preserved':True,'prior_scope':'engineering amplitude degradation prior, not a verified law for every bearing'}
