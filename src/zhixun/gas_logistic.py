"""Class-balanced convex gas readout, preserving native CPU MLP and Adam state."""
import copy
import numpy as np
from zhixun.a_gas_runtime import GasReadoutModel,fit_gas_head,enable_gas_head,_shape
KEY='dg_gas_logistic_v4'
def design(model,x):
    h=model.gas_readout
    return np.c_[np.clip((_shape(x,h.scale)-h.center)/h.spread,-8.,8.),np.ones(len(x))]
class LogisticGasModel(GasReadoutModel):
    def predict(self,x):
        p=self.meta[KEY]
        original=self.forward(self.normalized(x))[1]
        logits=(1-p['share'])*original+p['share']*(design(self,x)@np.asarray(p['coefficients']))/p['temperature']
        logits-=logits.max(axis=1,keepdims=True);prob=np.exp(logits)
        return prob/prob.sum(axis=1,keepdims=True)
def enable_logistic(model):
    if KEY not in model.meta:return model
    enable_gas_head(model);p=model.meta[KEY];w=np.asarray(p['coefficients'])
    if model.meta['profile']!='A' or w.shape!=(129,6) or not np.isfinite(w).all() or not 0<=p['share']<=1 or not np.isfinite(p['temperature']) or p['temperature']<1e-6:
        raise ValueError('Invalid logistic gas readout')
    model.__class__=LogisticGasModel;return model
def fit_logistic(parent,x,y,*,l2=.03,share=.65):
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    if np.any(np.bincount(y,minlength=6)<3):raise ValueError('All gas classes need training support')
    m=fit_gas_head(copy.deepcopy(parent),x,y)[0];z=design(m,x)
    weights=len(y)/(6*np.bincount(y,minlength=6)[y]);target=np.eye(6)[y]
    def objective(flat):
        w=flat.reshape(129,6);score=z@w;logp=score-logsumexp(score,axis=1,keepdims=True)
        loss=-float(np.sum(weights*np.sum(target*logp,axis=1)))/len(y)+.5*l2*float(np.sum(w[:-1]**2))
        grad=z.T@((np.exp(logp)-target)*weights[:,None])/len(y);grad[:-1]+=l2*w[:-1]
        return loss,grad.ravel()
    result=minimize(objective,np.zeros(129*6),method='L-BFGS-B',jac=True,options={'maxiter':160,'ftol':1e-10,'gtol':1e-6})
    if not np.isfinite(result.x).all():raise ValueError('Nonfinite gas optimization')
    w=result.x.reshape(129,6);score=np.sort(z@w,axis=1);temperature=max(float(np.median(score[:,-1]-score[:,-2]))/5.,1e-6)
    m.meta[KEY]={'coefficients':w.tolist(),'temperature':temperature,'share':share,'l2':l2,'seed':42}
    return enable_logistic(m),{'strategy':'class_balanced_convex_logistic_shape_readout','fit_rows':len(y),'l2':l2,'share':share,
       'optimizer_iterations':int(result.nit),'converged':bool(result.success),'objective':float(result.fun),'seed':42}
