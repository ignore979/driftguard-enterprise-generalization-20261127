"""Train-only class density penalties for gas logits under calibration drift."""
import copy
import numpy as np
from zhixun.a_gas_runtime import _shape
from zhixun.stage_calibration import GAS_KEY,CalibratedGasModel
KEY='dg_gas_density_v3'

def representation(model,x):
    r=model.gas_readout
    return np.clip((_shape(x,r.scale)-r.center)/r.spread,-8.,8.)

def distance(z,p):
    center=np.asarray(p['center']);variance=np.asarray(p['variance'])
    return np.mean((z[:,None,:]-center[None,:,:])**2/variance[None,:,:],axis=2)

class DensityGasModel(CalibratedGasModel):
    def predict(self,x):
        if not len(x):return np.empty((0,len(self.meta['classes'])))
        original=self.forward(self.normalized(x))[1];base=self.meta[GAS_KEY]
        logits=(1-base['share'])*original+base['share']*self.gas_readout.logits(x)+np.asarray(base['bias'])
        p=self.meta[KEY];d=distance(representation(self,x),p)
        penalty=p['alpha']*np.maximum(d/np.asarray(p['reference'])-1.,0.)
        if p.get('relative_only',False):
            index=self.meta['classes'].index('Toluene');norm=d/np.asarray(p['reference'])
            other=np.min(np.delete(norm,index,axis=1),axis=1)
            penalty[:]=0.;penalty[:,index]=p['alpha']*np.maximum(norm[:,index]-other-p['relative_margin'],0.)
        elif p['toluene_only']:
            mask=np.zeros(6);mask[self.meta['classes'].index('Toluene')]=1;penalty*=mask
        logits-=penalty;logits-=logits.max(axis=1,keepdims=True)
        prob=np.exp(logits);return prob/prob.sum(axis=1,keepdims=True)

def enable_density(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta['profile']!='A' or GAS_KEY not in model.meta or not 0<p['alpha']<=10 or type(p['toluene_only']) is not bool:
        raise ValueError('Invalid density calibration')
    for name,shape in [('center',(6,128)),('variance',(6,128)),('reference',(6,))]:
        a=np.asarray(p[name])
        if a.shape!=shape or not np.isfinite(a).all() or name!='center' and np.any(a<=0):raise ValueError('Invalid density array')
    model.__class__=DensityGasModel;return model

def fit_density(parent,x,y,*,alpha=1.,shrink=.5,toluene_only=True,relative_only=False,relative_margin=0.):
    if GAS_KEY not in parent.meta or np.any(np.bincount(y,minlength=6)<3):raise ValueError('Density needs a trained gas parent and real class support')
    model=copy.deepcopy(parent);rng=np.random.default_rng(43)
    augmented=[x]+[x*np.exp(rng.normal(0,.06,x.shape[1])) for _ in range(6)]
    z=representation(model,np.concatenate(augmented));labels=np.tile(y,7)
    global_var=np.maximum(z.var(axis=0),.02)
    center=np.array([np.median(z[labels==i],axis=0) for i in range(6)])
    variance=np.array([shrink*global_var+(1-shrink)*z[labels==i].var(axis=0) for i in range(6)])
    p={'alpha':alpha,'shrink':shrink,'toluene_only':toluene_only,'center':center.tolist(),
       'variance':np.maximum(variance,.02).tolist(),'seed':43,'augmentation_noise':.06,'relative_only':relative_only,'relative_margin':relative_margin}
    d=distance(z,p);p['reference']=[max(float(np.quantile(d[labels==i,i],.95)),.01) for i in range(6)]
    model.meta[KEY]=p
    return enable_density(model),{'strategy':'train_only_class_density','fit_rows':len(y),'derived_fit_rows':len(labels),
                                 'alpha':alpha,'shrink':shrink,'toluene_only':toluene_only,'seed':43,'relative_only':relative_only,'relative_margin':relative_margin}
