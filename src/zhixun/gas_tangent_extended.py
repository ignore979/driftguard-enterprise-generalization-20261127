"""Train-only directional consistency regularization of the ordinary gas head."""
import numpy as np
from zhixun.a_gas_runtime import HEAD_KEY, _shape, enable_gas_head
from zhixun.stage_calibration import enable_calibration
from zhixun.gas_gain_scheme import fit_gain_scheme, gain_views
KEY = 'dg_gas_tangent_extended_v1'

def fit_tangent(parent, x, y, *, strength=.01, stress=.12):
    if not np.isfinite(strength) or not 0 <= strength <= 8 or stress not in (.08,.12):
        raise ValueError('Invalid tangent regularization')
    model, info = fit_gain_scheme(parent,x,y,noise=.02,group_size=16,symmetric=True,share=.85)
    if strength == 0:
        return model, {**info,'tangent_strength':0.}
    p=model.meta[HEAD_KEY];scale=np.array(p['scale']);center=np.array(p['center']);spread=np.array(p['spread'])
    def design(a):return np.c_[np.clip((_shape(a,scale)-center)/spread,-8,8),np.ones(len(a))]
    ax,ay=gain_views(x,y,noise=.02,group_size=16,symmetric=True)
    z=design(ax);counts=np.bincount(ay,minlength=6)
    gram=(z.T/counts[ay])@z
    penalty=np.eye(z.shape[1])*.03;penalty[-1,-1]=1e-8
    origin=design(x);real_counts=np.bincount(y,minlength=6);rng=np.random.default_rng(64327)
    tangent=np.zeros_like(gram)
    for _ in range(4):
        shift=rng.normal(0,stress,x.shape[1])
        for sign in (-1,1):
            delta=design(x*np.exp(sign*shift))-origin
            tangent+=(delta.T/real_counts[y])@delta/8
    coef=np.linalg.solve(gram+penalty+strength*tangent,(z.T/counts[ay])@np.eye(6)[ay])
    logits=np.sort(z@coef,axis=1)
    p['coefficients']=coef.tolist();p['temperature']=max(float(np.median(logits[:,-1]-logits[:,-2]))/5,1e-6)
    model.meta[KEY]={'strength':strength,'stress':stress,'seed':64327,'fit_rows':len(y)}
    enable_gas_head(model);enable_calibration(model)
    return model,{**info,**model.meta[KEY],'native_parameters_scaler_adam_preserved':True}
