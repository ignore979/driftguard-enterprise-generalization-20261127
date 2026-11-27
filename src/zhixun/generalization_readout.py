"""CPU residual readouts with train-only condition normalization and parent ancestry."""
from __future__ import annotations
import base64
import copy
import hashlib
import math
import time
import zlib
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_boost_runtime import HEAD_KEY as C_KEY,BoundedBoostModel
from zhixun.stage_calibration import SAFETY_KEY,BearingSafetyModel
from zhixun.phase2_models import physical_features

KEY='dg_generalization_readout_v3'
LIMIT=4*1024*1024

def base_predict(model,x):
    if SAFETY_KEY in model.meta:return BearingSafetyModel.predict(model,x)
    if C_KEY in model.meta:return BoundedBoostModel.predict(model,x)
    return Model.predict(model,x)

def features(model,x,payload,base):
    z=physical_features(model,x);mode=payload['feature_mode']
    if mode=='condition':
        from zhixun.c_round_model import OPERATING_SETTING
        regime=np.rint(x[:,model.meta['paths'].index(OPERATING_SETTING)]).astype(int)
        normalized=np.zeros_like(x)
        for name in np.unique(regime):
            spec=payload['conditions'].get(str(name),payload['fallback'])
            mask=regime==name
            normalized[mask]=(x[mask]-np.asarray(spec['center']))/np.asarray(spec['scale'])
        z=np.column_stack((z,np.clip(normalized,-100,100)))
    elif mode=='robust':
        z=np.column_stack((z,np.arcsinh(x/np.asarray(payload['raw_scale']))))
    elif mode!='raw':raise ValueError('Unknown readout feature mode')
    return np.ascontiguousarray(np.column_stack((z,base/model.meta['target_scale'])),dtype=np.float32)

def correction(base,raw,p):
    delta=raw-base if p['target']=='direct' else raw
    if p.get('up_ceiling') is not None:
        delta=np.minimum(delta,np.maximum(p['up_ceiling']-base,0.)/p['share'])
    if p['guard_near']:
        low,high=(40.,100.) if p['task']=='C' else (100.,400.)
        delta=np.where(delta>0,delta*np.clip((base-low)/(high-low),0,1),delta)
    if p['cap'] is not None:delta=np.clip(delta,-p['cap'],p['cap'])
    return np.maximum(0.,base+p['share']*delta)

class GeneralizationReadoutModel(BoundedBoostModel):
    def predict(self,x):
        base=base_predict(self,x)
        if not len(base):return base
        p=self.meta[KEY];raw=self.generalization_booster.predict(features(self,x,p,base),num_threads=1)
        if raw.shape!=base.shape or not np.isfinite(raw).all():raise ValueError('Invalid readout output')
        return correction(base,raw,p)

def enable_readout(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if p['task']!=model.meta['profile'] or p['task'] not in ('B','C') or p['target'] not in ('direct','residual'):
        raise ValueError('Readout task or target mismatch')
    if not 0<p['share']<=1 or p['cap'] is not None and (not math.isfinite(p['cap']) or p['cap']<=0):
        raise ValueError('Invalid correction settings')
    if p.get('up_ceiling') is not None and (not math.isfinite(p['up_ceiling']) or p['up_ceiling']<=0):
        raise ValueError('Invalid upward trust limit')
    if type(p['guard_near']) is not bool or len(p['state'])>LIMIT:raise ValueError('Invalid readout budget')
    decoder=zlib.decompressobj();native=decoder.decompress(base64.b64decode(p['state'],validate=True),LIMIT+1)
    if len(native)>LIMIT or not decoder.eof or decoder.unused_data or hashlib.sha256(native).hexdigest()!=p['sha256']:
        raise ValueError('Invalid readout state')
    import lightgbm as lgb
    booster=lgb.Booster(model_str=native.decode())
    x=np.zeros((1,len(model.mean)));base=base_predict(model,x)
    if booster.num_feature()!=features(model,x,p,base).shape[1] or not 1<=booster.num_trees()<=320:
        raise ValueError('Readout architecture differs')
    model.generalization_booster=booster;model.__class__=GeneralizationReadoutModel
    return model

def fit_readout(parent,x,y,*,feature_mode='raw',target='residual',objective='regression',share=1.,
                guard_near=False,cap=None,trees=240,min_leaf=100,near_weight=1.,long_weight=1.,
                groups=None,balanced_groups=False,deadline=math.inf):
    if KEY in parent.meta:raise ValueError('Fit only once against a confirmed parent')
    if parent.meta['profile'] not in ('B','C') or x.shape!=(len(y),len(parent.mean)) or not len(y):raise ValueError('Invalid training projection')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y<0):raise ValueError('Nonfinite readout inputs')
    p={'task':parent.meta['profile'],'feature_mode':feature_mode,'target':target,'share':share,
       'guard_near':guard_near,'cap':cap}
    if feature_mode=='condition':
        from zhixun.c_round_model import OPERATING_SETTING
        col=parent.meta['paths'].index(OPERATING_SETTING);regime=np.rint(x[:,col]).astype(int)
        def spec(a):return {'center':np.median(a,axis=0).tolist(),'scale':np.maximum(a.std(axis=0),1e-6).tolist()}
        p['conditions']={str(g):spec(x[regime==g]) for g in np.unique(regime)};p['fallback']=spec(x)
    if feature_mode=='robust':p['raw_scale']=np.maximum(np.median(np.abs(x),axis=0),1e-5).tolist()
    base=parent.predict(x);z=features(parent,x,p,base)
    threshold=50 if p['task']=='C' else 100
    weights=np.where(y<threshold,near_weight,np.where(y>200 if p['task']=='C' else y>1000,long_weight,1.))
    if balanced_groups:
        if groups is None or len(groups)!=len(y):raise ValueError('Missing train-only group weights')
        _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
        weights*=.25+.75*len(y)/(len(counts)*counts[inverse])
    label=y-base if target=='residual' else y
    import lightgbm as lgb
    settings={'objective':objective,'verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,
              'force_col_wise':True,'num_leaves':31,'max_depth':7,'min_data_in_leaf':min_leaf,
              'learning_rate':.05,'lambda_l2':20.,'max_bin':127}
    if objective=='quantile':settings['alpha']=.45
    def budget(_):
        if time.monotonic()>=deadline:raise TimeoutError('Readout training budget elapsed')
    budget(None)
    booster=lgb.train(settings,lgb.Dataset(z,label=label,weight=weights),num_boost_round=trees,callbacks=[budget])
    native=booster.model_to_string().encode()
    if len(native)>LIMIT:raise ValueError('Readout exceeds byte budget')
    p.update(state=base64.b64encode(zlib.compress(native)).decode(),sha256=hashlib.sha256(native).hexdigest())
    model=copy.deepcopy(parent);model.meta[KEY]=p
    return enable_readout(model),{'strategy':'generalization_readout_v3','objective':objective,'feature_mode':feature_mode,
        'target':target,'share':share,'guard_near':guard_near,'cap':cap,'trees':booster.num_trees(),
        'min_leaf':min_leaf,'near_weight':near_weight,'long_weight':long_weight,'balanced_groups':balanced_groups,
        'fit_rows':len(y),'seed':42,'parent_mlp_scaler_adam_preserved':True}
