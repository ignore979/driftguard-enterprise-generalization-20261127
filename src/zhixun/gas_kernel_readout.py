"""Class-balanced landmark RBF readout, bounded state and train-only augmentation."""
import copy
import numpy as np
from zhixun.a_gas_runtime import _shape,HEAD_KEY
from zhixun.stage_calibration import GAS_KEY,CalibratedGasModel
from zhixun.gas_gain_scheme import fit_gain_scheme,gain_views
KEY='dg_gas_kernel_v1'
def project(x,p):return np.clip((_shape(x,np.asarray(p['scale']))-np.asarray(p['center']))/np.asarray(p['spread']),-8,8)
def design(z,p):
    landmarks=np.asarray(p['landmarks']);d=np.maximum((z*z).sum(axis=1)[:,None]+(landmarks*landmarks).sum(axis=1)[None,:]-2*z@landmarks.T,0)/128
    return np.c_[np.exp(-p['gamma']*d),np.ones(len(z))]
class KernelGasModel(CalibratedGasModel):
    def predict(self,x):
        p=self.meta[KEY];raw=design(project(x,p),p)@np.asarray(p['coefficients'])/p['temperature']
        old=self.forward(self.normalized(x))[1];logits=.15*old+.85*raw+np.asarray(self.meta[GAS_KEY]['bias'])
        logits-=logits.max(axis=1,keepdims=True);prob=np.exp(logits);return prob/prob.sum(axis=1,keepdims=True)
def enable_kernel(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY];lm=np.asarray(p['landmarks']);coef=np.asarray(p['coefficients'])
    if model.meta.get('profile')!='A' or lm.ndim!=2 or lm.shape[1]!=128 or not 6<=len(lm)<=144 or coef.shape!=(len(lm)+1,6):raise ValueError('Invalid gas kernel dimensions')
    arrays=[lm,coef]
    for k in ('scale','center','spread'):
        a=np.asarray(p[k]);arrays.append(a)
        if a.shape!=(128,):raise ValueError('Invalid gas kernel normalization')
    if not all(np.isfinite(a).all() for a in arrays) or min(p['scale'])<1e-8 or min(p['spread'])<1e-6 or not 0<p['gamma']<=4 or not np.isfinite(p['temperature']) or p['temperature']<1e-6:raise ValueError('Invalid gas kernel numerical settings')
    model.__class__=KernelGasModel;return model
def fit_kernel(parent,x,y,*,gamma=.5,ridge=.003):
    if gamma not in (.125,.5,2.) or ridge not in (.003,.03) or np.any(np.bincount(y,minlength=6)<3):raise ValueError('Invalid kernel fit configuration')
    model,_=fit_gain_scheme(parent,x,y,noise=.04,group_size=1,symmetric=True,share=.85)
    h=model.meta[HEAD_KEY];p={k:copy.deepcopy(h[k]) for k in ('scale','center','spread')};p.update(gamma=gamma,ridge=ridge)
    z=project(x,p);indices=np.concatenate([np.flatnonzero(y==c)[np.linspace(0,np.sum(y==c)-1,min(24,np.sum(y==c)),dtype=int)] for c in range(6)])
    p['landmarks']=z[indices].tolist();ax,ay=gain_views(x,y,noise=.04,group_size=1,symmetric=True)
    design_matrix=design(project(ax,p),p);count=np.bincount(ay,minlength=6);weighted=design_matrix.T/count[ay]
    penalty=np.eye(design_matrix.shape[1])*ridge;penalty[-1,-1]=1e-8
    coef=np.linalg.solve(weighted@design_matrix+penalty,weighted@np.eye(6)[ay]);raw=np.sort(design_matrix@coef,axis=1)
    p['coefficients']=coef.tolist();p['temperature']=max(float(np.median(raw[:,-1]-raw[:,-2]))/5,1e-6)
    model.meta[KEY]=p
    return enable_kernel(model),{'strategy':'landmark_RBF_class_balanced','gamma':gamma,'ridge':ridge,'landmarks':len(indices),'fit_rows':len(y),'derived_rows':len(ay),'seed':42,'native_parameters_scaler_adam_preserved':True}
