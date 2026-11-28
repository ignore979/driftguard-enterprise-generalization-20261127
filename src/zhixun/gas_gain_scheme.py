"""Train-only paired gain augmentation; grouping is an explicit stress proxy."""
import copy
import numpy as np
from zhixun.a_gas_runtime import fit_gas_head
from zhixun.stage_calibration import GAS_KEY,enable_calibration
KEY='dg_gas_gain_scheme_v1'

def gain_views(x,y,*,noise,group_size=1,symmetric=True,seed=42):
    x=np.asarray(x,dtype=float);y=np.asarray(y)
    if x.shape!=(len(y),128) or not len(y) or y.dtype.kind not in 'iu' or y.min()<0 or y.max()>5 or not np.isfinite(x).all():raise ValueError('Invalid gas training rows')
    if not np.isfinite(noise) or not 0<=noise<=.2 or type(group_size) is not int or group_size not in (1,8,16) or type(symmetric) is not bool:raise ValueError('Invalid gain protocol')
    if np.any(np.bincount(y,minlength=6)<3):raise ValueError('Insufficient real class support')
    rng=np.random.default_rng(seed);views=[x]
    if noise:
        for _ in range(3 if symmetric else 6):
            shift=np.repeat(rng.normal(0,noise,128//group_size),group_size)
            views.append(x*np.exp(shift))
            if symmetric:views.append(x*np.exp(-shift))
    return np.concatenate(views),np.tile(y,len(views))

def fit_gain_scheme(parent,x,y,*,noise=.04,group_size=8,symmetric=True,share=.85):
    if not np.isfinite(share) or not 0<=share<=1:raise ValueError('Invalid calibrated share')
    ax,ay=gain_views(x,y,noise=noise,group_size=group_size,symmetric=symmetric)
    m=copy.deepcopy(parent);m,head=fit_gas_head(m,ax,ay)
    bias_default=np.zeros(6);bias_default[parent.meta['classes'].index('Toluene')]=-1.
    previous=parent.meta.get(GAS_KEY,{'share':share,'noise':noise,'toluene_penalty':1.,'seed':42,'bias':bias_default.tolist()})
    bias=np.asarray(previous['bias']).copy()
    m.meta[GAS_KEY]={**previous,'share':share,'noise':noise,'bias':bias.tolist()}
    m.meta[KEY]={'noise':noise,'group_size':group_size,'symmetric':symmetric,'share':share,'seed':42}
    return enable_calibration(m),{'strategy':'paired_group_gain_training_only','fit_rows':len(y),'derived_rows':len(ay),'head':head,**m.meta[KEY]}
