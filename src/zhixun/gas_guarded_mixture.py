"""Small anchored logit mixtures; preserve the confirmed gas readout and native MLP."""
import copy
import numpy as np
from zhixun.stage_calibration import CalibratedGasModel,GAS_KEY
from zhixun.robust_gas import fit_robust_gas,enable_robust_gas,features,KEY as AUX
KEY='dg_gas_anchored_mixture_v4'
class AnchoredGasModel(CalibratedGasModel):
    def predict(self,x):
        alpha=self.meta[KEY]['alpha']
        if alpha==0:return CalibratedGasModel.predict(self,x)
        base=self.meta[GAS_KEY];p=self.meta[AUX];original=self.forward(self.normalized(x))[1]
        confirmed=(1-base['share'])*original+base['share']*self.gas_readout.logits(x)+np.asarray(base['bias'])
        scores=[]
        for h in p['heads']:
            coef=np.asarray(h['coefficients']);z=features(x,h)
            scores.append((z@coef[:-1]+coef[-1])/h['temperature'])
        auxiliary=(1-p['share'])*original+p['share']*np.mean(scores,axis=0)
        logits=(1-alpha)*confirmed+alpha*auxiliary;logits-=logits.max(axis=1,keepdims=True)
        prob=np.exp(logits);return prob/prob.sum(axis=1,keepdims=True)
def enable_anchored(model):
    if KEY not in model.meta:return model
    if GAS_KEY not in model.meta or not 0<=model.meta[KEY]['alpha']<=.25:raise ValueError('Invalid anchored gas mixture')
    enable_robust_gas(model);model.__class__=AnchoredGasModel;return model
def fit_anchored(parent,x,y,*,alpha=.1,auxiliary='ensemble'):
    if GAS_KEY not in parent.meta:raise ValueError('Anchored gas mixture requires confirmed calibration')
    if auxiliary=='ensemble':p=dict(share=.65,ridge=.1,noise=.06,transforms=('shape','shape','shape'))
    elif auxiliary=='hybrid':p=dict(share=.5,ridge=.1,noise=.04,transforms=('shape','root'))
    else:raise ValueError('Unknown auxiliary recipe')
    model,info=fit_robust_gas(parent,x,y,**p);model.meta[KEY]={'alpha':alpha,'auxiliary':auxiliary}
    return enable_anchored(model),{**info,'strategy':'anchored_logit_mixture','alpha':alpha,'auxiliary':auxiliary}
