"""Group-robust B residual fit; device groups are training-only weights."""
import copy
import numpy as np
from zhixun.b_residual_tail import fit_asymmetric_residual
from zhixun.stage_calibration import fit_bearing_safety
from zhixun.vendor.model import Model
def fit_group_dro(parent,x,y,groups,*,eta=.1,penalty=.015,step=.5,iterations=4):
    state=parent.meta.get('b_projection_residual')
    if state is None or len(groups)!=len(y):raise ValueError('DRO needs a confirmed B residual and training groups')
    keys,inverse,count=np.unique(groups,return_inverse=True,return_counts=True)
    candidate=copy.deepcopy(parent);width=state['parent_hidden'];before=parent.params['w2'][width:,0].copy()
    gw=np.ones(len(keys))/len(keys);history=[]
    for i in range(iterations):
        weights=gw[inverse]/count[inverse]
        fit_asymmetric_residual(candidate,x,y,weights,parent_width=width,penalty=penalty,multiplier=4.)
        error=Model.predict(candidate,x)-y
        losses=np.array([np.mean(error[inverse==j]**2) for j in range(len(keys))])
        history.append({'iteration':i,'group_rmse':np.sqrt(losses).tolist(),'weights':gw.tolist()})
        scaled=losses/max(float(np.mean(losses)),1.)
        gw*=np.exp(np.clip(eta*(scaled-float(np.mean(scaled))),-2,2));gw/=gw.sum()
    candidate.params['w2'][width:,0]=before+step*(candidate.params['w2'][width:,0]-before)
    # Exact same input-only safety head family as the published B control.
    candidate,safety=fit_bearing_safety(candidate,x,y,threshold=.75,strength=.75)
    return candidate,{'strategy':'train_group_robust_asymmetric_ridge','groups':keys.tolist(),'eta':eta,
       'penalty':penalty,'step':step,'iterations':iterations,'history':history,'safety':safety,
       'inference_device_metadata_used':False,'seed':42}
