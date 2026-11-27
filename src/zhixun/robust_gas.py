"""Training-only gas ensembles with symmetric calibration stress and no class bias."""
import copy
import numpy as np
from zhixun.a_gas_runtime import GasReadoutModel

KEY='dg_gas_robust_ensemble_v4'

def features(x,p):
    raw=np.asarray(x,dtype=np.float64)
    magnitude=np.maximum(np.max(np.abs(raw),axis=1,keepdims=True),1e-30)
    z=(raw/magnitude)/np.asarray(p['raw_scale'])
    if p['transform']=='root':z=np.sign(z)*np.sqrt(np.abs(z))
    elif p['transform']!='shape':raise ValueError('Invalid robust gas transform')
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-30)
    return np.clip((z-np.asarray(p['center']))/np.asarray(p['spread']),-8.,8.)

class RobustGasModel(GasReadoutModel):
    def predict(self,x):
        if not len(x):return np.empty((0,6))
        p=self.meta[KEY]
        original=self.forward(self.normalized(x))[1]
        scores=[]
        for head in p['heads']:
            z=features(x,head);coef=np.asarray(head['coefficients'])
            scores.append((z@coef[:-1]+coef[-1])/head['temperature'])
        logits=(1-p['share'])*original+p['share']*np.mean(scores,axis=0)
        logits-=logits.max(axis=1,keepdims=True)
        prob=np.exp(logits)
        return prob/prob.sum(axis=1,keepdims=True)

def enable_robust_gas(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta['profile']!='A' or len(model.meta['classes'])!=6 or len(model.meta['paths'])!=128:
        raise ValueError('Invalid robust gas model identity')
    if not 0<=p['share']<=1 or not 1<=len(p['heads'])<=3:raise ValueError('Invalid robust gas mixture')
    for h in p['heads']:
        if h['transform'] not in ('shape','root') or not np.isfinite(h['temperature']) or h['temperature']<1e-6:
            raise ValueError('Invalid robust gas transform or temperature')
        for name,shape in [('raw_scale',(128,)),('center',(128,)),('spread',(128,)),('coefficients',(129,6))]:
            a=np.asarray(h[name])
            if a.shape!=shape or not np.isfinite(a).all() or name in ('raw_scale','spread') and np.any(a<=0):
                raise ValueError('Invalid robust gas head array '+name)
    model.__class__=RobustGasModel
    return model

def fit_robust_gas(parent,x,y,*,share=.65,ridge=.1,noise=.04,transforms=('shape',),seed=42):
    if x.shape!=(len(y),128) or np.any(np.bincount(y,minlength=6)<3):
        raise ValueError('Robust gas fitting requires all six training classes')
    model=copy.deepcopy(parent)
    if not 0<=noise<=.2 or ridge<=0:raise ValueError('Invalid robust gas fit parameters')
    heads=[];rng=np.random.default_rng(seed)
    for transform in transforms:
        augmented=[x]
        for _ in range(3):
            shift=rng.normal(0,noise,size=128)
            augmented.extend([x*np.exp(shift),x*np.exp(-shift)])
        ax=np.concatenate(augmented);ay=np.tile(y,len(augmented))
        raw_scale=np.maximum(np.median(np.abs(x),axis=0),1e-8)
        p={'transform':transform,'raw_scale':raw_scale.tolist(),'center':np.zeros(128).tolist(),'spread':np.ones(128).tolist()}
        raw=features(ax,p)
        p.update(center=np.median(raw,axis=0).tolist(),spread=np.maximum(raw.std(axis=0),1e-6).tolist())
        z=np.c_[features(ax,p),np.ones(len(ax))]
        counts=np.bincount(ay,minlength=6);weighted=z.T/counts[ay]
        penalty=np.eye(129)*ridge;penalty[-1,-1]=1e-8
        coef=np.linalg.solve(weighted@z+penalty,weighted@np.eye(6)[ay])
        logits=np.sort(z@coef,axis=1)
        temperature=max(float(np.median(logits[:,-1]-logits[:,-2]))/5.,1e-6)
        p.update(coefficients=coef.tolist(),temperature=temperature)
        heads.append(p)
    model.meta[KEY]={'share':share,'heads':heads,'ridge':ridge,'noise':noise,'seed':seed,'transforms':list(transforms)}
    return enable_robust_gas(model),{'strategy':'symmetric_gain_balanced_ridge_no_class_bias','original_rows':len(y),
          'derived_rows_per_head':len(y)*7,'head_count':len(heads),'share':share,'ridge':ridge,'noise':noise,'seed':seed}
