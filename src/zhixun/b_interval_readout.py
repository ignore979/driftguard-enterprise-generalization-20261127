"""A train-only RUL interval distribution with confidence-gated residual correction."""
import base64,copy,hashlib,zlib,math
import numpy as np
from zhixun.generalization_readout import base_predict,KEY as REGRESSION_KEY
from zhixun.phase2_models import physical_features
from zhixun.stage_calibration import BearingSafetyModel
KEY='dg_b_interval_v1'
LIMIT=4*1024*1024
EDGES=np.array([50.,100.,200.,400.,800.,1200.,1800.,2200.])
def features(model,x):return np.ascontiguousarray(physical_features(model,x),dtype=np.float32)
def correction(base,prob,p):
    expected=prob@np.asarray(p['means'])
    delta=expected-base
    failure=prob[:,:2].sum(axis=1);long=prob[:,6:].sum(axis=1)
    up=np.clip((long-.35)/.45,0,1)*np.clip((.4-failure)/.4,0,1)
    down=np.clip((failure-.15)/.6,0,1)
    return np.maximum(0.,base+p['share']*np.where(delta>0,delta*up,delta*down))
class IntervalReadoutModel(BearingSafetyModel):
    def predict(self,x):
        base=base_predict(self,x)
        if not len(base):return base
        prob=self.interval_booster.predict(features(self,x),num_threads=1)
        if prob.shape!=(len(x),9) or not np.isfinite(prob).all():raise ValueError('Invalid RUL distribution')
        return correction(base,prob,self.meta[KEY])
def enable_interval(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta.get('profile')!='B' or REGRESSION_KEY in model.meta or not isinstance(p,dict):raise ValueError('Incompatible RUL interval parent')
    means=np.asarray(p['means'])
    if means.shape!=(9,) or not np.isfinite(means).all() or np.any(means<0) or not 0<p['share']<=1 or not math.isfinite(p['share']) or len(p['state'])>LIMIT:raise ValueError('Invalid interval settings')
    decoder=zlib.decompressobj();native=decoder.decompress(base64.b64decode(p['state'],validate=True),LIMIT+1)
    if len(native)>LIMIT or not decoder.eof or decoder.unused_data or hashlib.sha256(native).hexdigest()!=p['sha256']:raise ValueError('Invalid interval state')
    import lightgbm as lgb
    booster=lgb.Booster(model_str=native.decode())
    if booster.num_feature()!=features(model,np.zeros((1,len(model.mean)))).shape[1] or not 1<=booster.num_trees()<=900 or booster.num_model_per_iteration()!=9:raise ValueError('Invalid interval architecture')
    model.interval_booster=booster;model.__class__=IntervalReadoutModel
    return model
def fit_interval(parent,x,y,groups,*,share=.5,balanced=True):
    if parent.meta.get('profile')!='B' or KEY in parent.meta or REGRESSION_KEY in parent.meta or x.shape!=(len(y),len(parent.mean)) or len(groups)!=len(y) or not len(y) or not np.isfinite(y).all() or np.any(y<0):raise ValueError('Invalid interval training')
    labels=np.searchsorted(EDGES,y,side='right')
    defaults=np.array([25.,75.,150.,300.,600.,1000.,1500.,2000.,2400.])
    means=np.array([float(y[labels==i].mean()) if np.any(labels==i) else defaults[i] for i in range(9)])
    weights=np.ones(len(y))
    if balanced:
        _,ix,counts=np.unique(groups,return_inverse=True,return_counts=True);weights=.25+.75*len(y)/(len(counts)*counts[ix])
    import lightgbm as lgb
    settings={'objective':'multiclass','num_class':9,'verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,'force_col_wise':True,'num_leaves':15,'max_depth':6,'min_data_in_leaf':80,'learning_rate':.05,'lambda_l2':20.,'max_bin':63}
    booster=lgb.train(settings,lgb.Dataset(features(parent,x),label=labels,weight=weights),num_boost_round=100)
    native=booster.model_to_string().encode()
    if len(native)>LIMIT:raise ValueError('Interval model exceeds byte budget')
    model=copy.deepcopy(parent);model.meta[KEY]={'means':means.tolist(),'edges':EDGES.tolist(),'share':share,'balanced':balanced,'state':base64.b64encode(zlib.compress(native)).decode(),'sha256':hashlib.sha256(native).hexdigest()}
    return enable_interval(model),{'strategy':'train_only_RUL_interval_confidence_correction','balanced':balanced,'share':share,'fit_rows':len(y),'bin_support':np.bincount(labels,minlength=9).tolist(),'means':means.tolist(),'seed':42,'trees':booster.num_trees(),'native_parameters_scaler_adam_preserved':True}
