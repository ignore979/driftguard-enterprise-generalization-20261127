"""Train-only nonlinear residual/readout experiments for stage-floor optimization.

The optional heads preserve the received MLP tensors, scalers and optimizer
counters. They consume physical inputs only; device/time metadata is for CV.
"""
from __future__ import annotations
import base64
import copy
import hashlib
import json
import math
import time
import zlib
import numpy as np
from zhixun.vendor.model import Model
from zhixun.a_gas_runtime import GasReadoutModel, HEAD_KEY as GAS_KEY, _shape
from zhixun.c_boost_runtime import BoundedBoostModel, HEAD_KEY as BOOST_KEY

KEY='dg_stage_floor_head_v1'
MAX_BYTES=4*1024*1024


def physical_features(model,x):
    """Unclipped standardized sensors plus documented B energy/amplitude ratios."""
    z=np.clip((np.asarray(x,dtype=np.float64)-model.mean)/model.scale,-1e6,1e6)
    if model.meta['profile']=='B':
        from zhixun.b_round_model import _ratio_pairs
        columns=[]
        for i,j in _ratio_pairs(model):
            columns.append(np.log1p(np.maximum(x[:,i],0))-np.log1p(np.maximum(x[:,j],0)))
        if columns:
            z=np.column_stack((z,*columns))
    return np.ascontiguousarray(z,dtype=np.float32)


def base_prediction(model,x):
    if model.meta['profile']=='A':
        return GasReadoutModel.predict(model,x) if GAS_KEY in model.meta else Model.predict(model,x)
    return BoundedBoostModel.predict(model,x) if BOOST_KEY in model.meta else Model.predict(model,x)


class StageResidualModel(BoundedBoostModel):
    def predict(self,x):
        base=base_prediction(self,x)
        if not len(base): return base
        payload=self.meta[KEY]
        raw=self.stage_booster.predict(physical_features(self,x),num_threads=1)
        up,down,tau=(payload[k] for k in ('up_cap','down_cap','soft_scale'))
        if up is None:
            delta=payload['step']*raw
        else:
            delta=np.where(raw>=0,up*np.tanh(raw/tau),down*np.tanh(raw/tau))
        return np.maximum(0.,base+delta)


def gas_features(x,payload):
    x=np.asarray(x,dtype=np.float64)
    scale=np.asarray(payload['scale'])
    if payload['transform']=='shape':
        z=_shape(x,scale)
    elif payload['transform']=='asinh':
        z=np.arcsinh(x/scale)
    elif payload['transform']=='hybrid':
        z=np.column_stack((_shape(x,scale),.15*np.arcsinh(x/scale)))
    else: raise ValueError('Unknown gas transform')
    return np.clip((z-np.asarray(payload['center']))/np.asarray(payload['spread']),-8.,8.)


def kernel(a,b,gamma):
    aa=np.einsum('ij,ij->i',a,a)[:,None]
    bb=np.einsum('ij,ij->i',b,b)[None,:]
    return np.exp(-gamma*np.maximum(aa+bb-2*a@b.T,0)/a.shape[1])


class StageGasModel(GasReadoutModel):
    def predict(self,x):
        p=self.meta[KEY]
        z=gas_features(x,p)
        anchor=np.asarray(p['anchors'])
        coef=np.asarray(p['coefficients'])
        scores=[]
        for start in range(0,len(z),2048):
            scores.append(kernel(z[start:start+2048],anchor,p['gamma'])@coef)
        logits=np.concatenate(scores) if scores else np.empty((0,len(self.meta['classes'])))
        if len(logits): logits=(logits-logits.max(axis=1,keepdims=True))/p['temperature']
        probabilities=np.exp(logits)
        if len(probabilities): probabilities/=probabilities.sum(axis=1,keepdims=True)
        share=p['share']
        return share*probabilities+(1-share)*base_prediction(self,x)


def enable_stage_head(model):
    if KEY not in model.meta: return model
    p=model.meta[KEY]
    if not isinstance(p,dict) or p.get('task')!=model.meta['profile']:
        raise ValueError('Stage head identity differs from CPU checkpoint')
    if p.get('kind')=='kernel_gas':
        if model.meta['profile']!='A': raise ValueError('Gas head task mismatch')
        count=len(p['anchors']); dimensions=256 if p['transform']=='hybrid' else 128
        for name,shape in (('scale',(128,)),('center',(dimensions,)),('spread',(dimensions,)),
                           ('anchors',(count,dimensions)),('coefficients',(count,6))):
            v=np.asarray(p[name],dtype=np.float64)
            if v.shape!=shape or not np.isfinite(v).all(): raise ValueError('Invalid kernel array '+name)
        if not 1<=count<=445 or np.asarray(p['scale']).min()<=0 or np.asarray(p['spread']).min()<=0:
            raise ValueError('Invalid kernel dimensions or scales')
        if not 0<p['temperature']<=10 or not 0<p['gamma']<=100 or not 0<=p['share']<=1:
            raise ValueError('Invalid kernel prediction settings')
        if count*dimensions+count*6+model.meta['parameter_count']>=100000:
            raise ValueError('Kernel head exceeds reference parameter budget')
        model.__class__=StageGasModel
    elif p.get('kind')=='bounded_residual_tree':
        if model.meta['profile'] not in ('B','C'): raise ValueError('Tree head task mismatch')
        for name in ('down_cap','soft_scale','step'):
            if not isinstance(p[name],(int,float)) or not math.isfinite(p[name]) or p[name]<=0:
                raise ValueError('Invalid residual setting')
        if p['up_cap'] is not None and (not math.isfinite(p['up_cap']) or p['up_cap']<=0):
            raise ValueError('Invalid upper correction cap')
        if not isinstance(p['state'],str) or len(p['state'])>MAX_BYTES:
            raise ValueError('Residual state exceeds byte limit')
        compressed=base64.b64decode(p['state'],validate=True)
        decoder=zlib.decompressobj(); native=decoder.decompress(compressed,MAX_BYTES+1)
        if len(native)>MAX_BYTES or not decoder.eof or decoder.unused_data or hashlib.sha256(native).hexdigest()!=p['sha256']:
            raise ValueError('Residual state digest or length mismatch')
        import lightgbm as lgb
        booster=lgb.Booster(model_str=native.decode('utf-8'))
        if booster.num_feature()!=physical_features(model,np.zeros((1,len(model.mean)))).shape[1] or booster.num_trees()>320:
            raise ValueError('Residual feature schema or tree count mismatch')
        model.stage_booster=booster
        model.__class__=StageResidualModel
    else: raise ValueError('Unknown stage head kind')
    return model


def fit_gas_kernel(parent,x,y,*,transform='shape',gamma=1.,ridge=.01,share=1.):
    if KEY in parent.meta: raise ValueError('A stage head can only be fitted once')
    counts=np.bincount(y,minlength=6)
    if x.shape!=(len(y),128) or min(counts)<2: raise ValueError('Incomplete gas fit')
    scale=np.maximum(np.median(np.abs(x),axis=0),1e-6)
    if transform=='shape': raw=_shape(x,scale)
    elif transform=='asinh': raw=np.arcsinh(x/scale)
    elif transform=='hybrid': raw=np.column_stack((_shape(x,scale),.15*np.arcsinh(x/scale)))
    else: raise ValueError('Unknown transform')
    p={'kind':'kernel_gas','task':'A','transform':transform,'scale':scale.tolist(),
       'center':np.median(raw,axis=0).tolist(),'spread':np.maximum(raw.std(axis=0),1e-6).tolist(),
       'gamma':gamma,'ridge':ridge,'share':share,'temperature':.1}
    z=gas_features(x,p)
    # A hybrid head has twice as many anchor features; keep the total below 100k.
    indexes=np.arange(len(x))
    max_anchors=330 if transform=='hybrid' else 445
    if len(indexes)>max_anchors:
        rng=np.random.default_rng(42)
        chosen=[]
        for label in range(6):
            local=np.flatnonzero(y==label)
            chosen.extend(rng.choice(local,min(len(local),max_anchors//6),replace=False).tolist())
        indexes=np.array(sorted(chosen))
    anchors=z[indexes]
    design=kernel(z,anchors,gamma)
    weights=len(y)/(6*counts[y]); weighted=design.T*weights
    gram=weighted@design+ridge*len(y)*np.eye(len(indexes))
    coef=np.linalg.solve(gram,weighted@np.eye(6)[y])
    scores=design@coef
    gaps=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
    p.update(anchors=anchors.tolist(),coefficients=coef.tolist(),temperature=max(float(np.median(gaps)) / 5.,1e-4))
    candidate=copy.deepcopy(parent); candidate.meta[KEY]=p
    return enable_stage_head(candidate),{'strategy':'kernel_gas','transform':transform,'gamma':gamma,'ridge':ridge,
                                         'share':share,'training_rows':len(x),'anchors':len(indexes),'seed':42}


def fit_stage_tree(parent,x,y,*,objective='regression',trees=160,up_cap=None,down_cap=1.,soft_scale=1.,
                   step=1.,near_multiplier=1.,leaves=15,min_leaf=80,deadline=math.inf):
    if KEY in parent.meta: raise ValueError('A stage head can only be fitted once')
    if y.shape!=(len(x),) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid aligned stage-head fit')
    import lightgbm as lgb
    features=physical_features(parent,x); base=parent.predict(x); residual=y-base
    threshold=100 if parent.meta['profile']=='B' else 50
    weights=np.where(y<threshold,near_multiplier,1.)
    settings={'verbosity':-1,'seed':42,'deterministic':True,'force_col_wise':True,'num_threads':1,
              'num_leaves':leaves,'max_depth':6,'min_data_in_leaf':min_leaf,'learning_rate':.045,
              'lambda_l2':30.,'max_bin':63,'objective':objective}
    if objective=='quantile': settings['alpha']=.4
    if objective=='soft_asymmetric':
        def gradients(pred,dataset):
            error=pred-dataset.get_label(); scale=np.where(error>0,40.,52.)
            magnitude=np.minimum(np.abs(error)/scale,6.)
            g=np.sign(error)*np.expm1(magnitude)/scale
            h=np.exp(magnitude)/(scale*scale)
            return g*weights,h*weights
        settings['objective']=gradients
    def budget(_):
        if time.monotonic()>=deadline: raise TimeoutError('Stage-head fit budget elapsed')
    budget(None)
    booster=lgb.train(settings,lgb.Dataset(features,label=residual,weight=weights),num_boost_round=trees,callbacks=[budget])
    native=booster.model_to_string().encode('utf-8')
    if len(native)>MAX_BYTES: raise ValueError('Residual model exceeds byte budget')
    candidate=copy.deepcopy(parent)
    candidate.meta[KEY]={'kind':'bounded_residual_tree','task':parent.meta['profile'],
                         'state':base64.b64encode(zlib.compress(native)).decode('ascii'),
                         'sha256':hashlib.sha256(native).hexdigest(),'up_cap':up_cap,'down_cap':down_cap,
                         'soft_scale':soft_scale,'step':step}
    return enable_stage_head(candidate),{'strategy':'bounded_residual_tree','objective':objective,'trees':booster.num_trees(),
                                         'up_cap':up_cap,'down_cap':down_cap,'soft_scale':soft_scale,'step':step,
                                         'near_multiplier':near_multiplier,'training_rows':len(y),'seed':42}
