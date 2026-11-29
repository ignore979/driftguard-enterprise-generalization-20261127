"""Train-only class-balanced shrinkage discriminants in the ordinary gas format."""
import numpy as np
from zhixun.gas_gain_scheme import gain_views,fit_gain_scheme
from zhixun.a_gas_runtime import HEAD_KEY,_shape,enable_gas_head
from zhixun.stage_calibration import enable_calibration
KEY='dg_gas_lda_v1'
def fit_lda(parent,x,y,*,shrinkage=.1,group_size=1):
    if shrinkage not in (.01,.1,.4) or group_size not in (1,16):raise ValueError('Invalid LDA regularization')
    model,info=fit_gain_scheme(parent,x,y,noise=.04 if group_size==1 else .02,group_size=group_size,symmetric=True,share=.85)
    ax,ay=gain_views(x,y,noise=.04 if group_size==1 else .02,group_size=group_size,symmetric=True)
    p=model.meta[HEAD_KEY];z=np.clip((_shape(ax,np.asarray(p['scale']))-np.asarray(p['center']))/np.asarray(p['spread']),-8,8)
    means=np.stack([z[ay==c].mean(axis=0) for c in range(6)])
    cov=sum((z[ay==c]-means[c]).T@(z[ay==c]-means[c])/max(int(np.sum(ay==c))-1,1)/6 for c in range(6))
    covariance=(1-shrinkage)*cov+shrinkage*np.diag(np.maximum(np.diag(cov),1e-3))+np.eye(128)*1e-4
    coef=np.linalg.solve(covariance,means.T);bias=-.5*np.sum(means*coef.T,axis=1)
    logits=np.sort(z@coef+bias,axis=1);p['coefficients']=np.vstack((coef,bias)).tolist();p['temperature']=max(float(np.median(logits[:,-1]-logits[:,-2]))/5,1e-6)
    model.meta[KEY]={'shrinkage':shrinkage,'group_size':group_size,'seed':42}
    enable_gas_head(model);enable_calibration(model)
    return model,{**info,'strategy':'class_balanced_shrinkage_discriminants','shrinkage':shrinkage,'native_parameters_scaler_adam_preserved':True}
