"""Train-only ridge/class-balance ablation using the deployed gas feature map."""
import copy
import numpy as np
from zhixun.a_gas_runtime import HEAD_KEY,_shape,enable_gas_head
from zhixun.stage_calibration import GAS_KEY,enable_calibration

KEY='dg_gas_readout_regularization_v1'

def fit_regularized(parent,x,y,*,ridge=.1,class_power=1.):
    if not np.isfinite([ridge,class_power]).all() or ridge<=0 or not 0<=class_power<=1:
        raise ValueError('Invalid gas ridge or class power')
    x=np.asarray(x,dtype=float);y=np.asarray(y)
    if x.shape!=(len(y),128) or y.shape!=(len(x),) or y.dtype.kind not in 'iu' or not len(y) or y.min()<0 or y.max()>5 or not np.isfinite(x).all():
        raise ValueError('Invalid authorized gas training matrix')
    if HEAD_KEY not in parent.meta or GAS_KEY not in parent.meta:raise ValueError('A calibrated readout parent is required')
    counts=np.bincount(y,minlength=6)
    if np.any(counts<3):raise ValueError('All classes need real support')
    model=copy.deepcopy(parent);noise=model.meta[GAS_KEY]['noise'];rng=np.random.default_rng(42)
    augmented=[x]
    if noise:
        for _ in range(6):augmented.append(x*np.exp(rng.normal(0,noise,x.shape[1])))
    ax=np.concatenate(augmented);ay=np.tile(y,len(augmented));h=model.meta[HEAD_KEY]
    design=np.c_[np.clip((_shape(ax,np.asarray(h['scale']))-np.asarray(h['center']))/np.asarray(h['spread']),-8.,8.),np.ones(len(ax))]
    c=np.bincount(ay,minlength=6);weights=c[ay].astype(float)**(-class_power);weights*=6/weights.sum()
    penalty=np.eye(129)*ridge;penalty[-1,-1]=1e-8
    coef=np.linalg.solve((design.T*weights)@design+penalty,(design.T*weights)@np.eye(6)[ay])
    logits=np.sort(design@coef,axis=1);temperature=max(float(np.median(logits[:,-1]-logits[:,-2]))/5.,1e-6)
    h.update(coefficients=coef.tolist(),temperature=temperature)
    model.meta[KEY]={'ridge':ridge,'class_power':class_power,'seed':42}
    enable_gas_head(model);enable_calibration(model)
    return model,{'strategy':'same_deployed_features_ridge_class_balance','ridge':ridge,'class_power':class_power,
                  'fit_rows':len(y),'derived_rows':len(ay),'seed':42,'public_fit_rows':0}
