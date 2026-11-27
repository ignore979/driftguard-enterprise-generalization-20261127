"""Training-only grouped-feature invariant gas readouts; original calibrated parent is retained."""
import copy
import numpy as np
from zhixun.stage_calibration import CalibratedGasModel,GAS_KEY
KEY='dg_gas_block_readout_v3'

def raw_features(x,p):
    block=x.reshape(-1,16,8);mode=p['mode']
    if mode=='drop-absolute':
        z=block[:,:,1:].reshape(-1,112)/np.asarray(p['raw_scale'])
        norm=np.linalg.norm(z,axis=1,keepdims=True)
        return z/np.maximum(norm,1e-8)
    slope=block[:,:,2:];slope=slope/np.maximum(np.linalg.norm(slope,axis=2,keepdims=True),1e-8)
    response=block[:,:,1]/np.asarray(p['raw_scale'])
    response=response/np.maximum(np.linalg.norm(response,axis=1,keepdims=True),1e-8)
    if mode=='transient-shape':return np.column_stack((response,slope.reshape(-1,96)))
    if mode=='response-shape':return np.column_stack((response,raw_features(x,{**p,'mode':'drop-absolute','raw_scale':p['full_scale']})))
    raise ValueError('Unknown grouped feature mode')

class BlockGasModel(CalibratedGasModel):
    def predict(self,x):
        if not len(x):return np.empty((0,6))
        p=self.meta[KEY];z=np.clip((raw_features(x,p)-np.asarray(p['center']))/np.asarray(p['scale']),-8,8)
        coef=np.asarray(p['coefficients']);new=(z@coef[:-1]+coef[-1])/p['temperature']
        new[:,self.meta['classes'].index('Toluene')]-=1.
        old=np.log(np.maximum(CalibratedGasModel.predict(self,x),1e-100))
        score=p['share']*new+(1-p['share'])*old;score-=score.max(axis=1,keepdims=True)
        probability=np.exp(score);return probability/probability.sum(axis=1,keepdims=True)

def enable_block(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY];dimensions={'drop-absolute':112,'transient-shape':112,'response-shape':128}.get(p['mode'])
    if model.meta['profile']!='A' or GAS_KEY not in model.meta or dimensions is None or not 0<p['share']<=1:
        raise ValueError('Invalid block gas readout')
    for name,shape in [('center',(dimensions,)),('scale',(dimensions,)),('coefficients',(dimensions+1,6))]:
        a=np.asarray(p[name])
        if a.shape!=shape or not np.isfinite(a).all() or name=='scale' and np.any(a<=0):raise ValueError('Invalid gas readout array')
    model.__class__=BlockGasModel;return model

def fit_block(parent,x,y,*,mode='transient-shape',share=.5,ridge=.03):
    if GAS_KEY not in parent.meta or x.shape!=(len(y),128) or min(np.bincount(y,minlength=6))<3:raise ValueError('Invalid grouped gas training projection')
    model=copy.deepcopy(parent);rng=np.random.default_rng(43)
    augmented=[x]
    for _ in range(6):
        gain=np.repeat(np.exp(rng.normal(0,.04,size=16)),8);augmented.append(x*gain)
    ax=np.concatenate(augmented);ay=np.tile(y,7);block=ax.reshape(-1,16,8)
    p={'mode':mode,'share':share,'ridge':ridge,
       'raw_scale':np.maximum(np.median(np.abs(block[:,:,1:] if mode=='drop-absolute' else block[:,:,1]),axis=0).reshape(-1),1e-6).tolist(),
       'full_scale':np.maximum(np.median(np.abs(block[:,:,1:].reshape(-1,112)),axis=0),1e-6).tolist()}
    raw=raw_features(ax,p);p['center']=np.median(raw,axis=0).tolist();p['scale']=np.maximum(raw.std(axis=0),1e-6).tolist()
    z=np.c_[np.clip((raw-np.asarray(p['center']))/np.asarray(p['scale']),-8,8),np.ones(len(ax))]
    counts=np.bincount(ay,minlength=6);weighted=z.T/counts[ay];penalty=np.eye(z.shape[1])*ridge;penalty[-1,-1]=1e-8
    coef=np.linalg.solve(weighted@z+penalty,weighted@np.eye(6)[ay]);scores=z@coef
    gap=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
    p.update(coefficients=coef.tolist(),temperature=max(float(np.median(gap))/5,1e-4))
    model.meta[KEY]=p
    return enable_block(model),{'strategy':'grouped_feature_gas_readout','mode':mode,'share':share,'ridge':ridge,
                               'fit_rows':len(y),'derived_rows':len(ay),'seed':43,'block_size':8,
                               'feature_group_structure_is_an_explicit_candidate_hypothesis':True}
