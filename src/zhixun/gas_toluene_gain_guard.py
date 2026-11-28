"""Change uncertain Toluene calls only with contrary grouped-gain evidence."""
import copy
import numpy as np
from zhixun.stage_calibration import CalibratedGasModel
from zhixun.gas_gain_anchor import KEY as ANCHOR,fit_gain_anchor,enable_gain_anchor,GainAnchorModel
KEY='dg_gas_toluene_gain_guard_v1'
def guarded_scores(base,proposal,toluene,*,margin=.5,parent_cap=2.):
    if not np.isfinite([margin,parent_cap]).all() or margin<0 or parent_cap<=0:raise ValueError('Invalid Toluene evidence thresholds')
    other=np.max(np.delete(base,toluene,axis=1),axis=1)
    old_margin=np.log(np.maximum(base[:,toluene],1e-300))-np.log(np.maximum(other,1e-300))
    other_new=np.max(np.delete(proposal,toluene,axis=1),axis=1)
    evidence=np.log(np.maximum(other_new,1e-300))-np.log(np.maximum(proposal[:,toluene],1e-300))
    mask=(base.argmax(axis=1)==toluene)&(proposal.argmax(axis=1)!=toluene)&(old_margin<=parent_cap)&(evidence>=margin)
    out=base.copy();out[mask]=proposal[mask];return out,mask
class TolueneGainGuard(GainAnchorModel):
 def predict(self,x):
    base=CalibratedGasModel.predict(self,x)
    if not len(x):return base
    t=self.meta['classes'].index('Toluene');potential=base.argmax(axis=1)==t
    if not np.any(potential):return base
    proposal=GainAnchorModel.predict(self,x[potential]);p=self.meta[KEY]
    out=base.copy();out[potential]=guarded_scores(base[potential],proposal,t,margin=p['margin'],parent_cap=p['parent_cap'])[0]
    return out
def enable_toluene_gain_guard(model):
 if KEY not in model.meta:return model
 p=model.meta[KEY]
 if not np.isfinite([p['margin'],p['parent_cap']]).all() or not 0<=p['margin']<=10 or not 0<p['parent_cap']<=10:raise ValueError('Invalid Toluene gain guard')
 if model.meta[ANCHOR]['alpha']!=1.:raise ValueError('Guard requires full contrary head evidence')
 enable_gain_anchor(model);model.__class__=TolueneGainGuard;return model
def fit_toluene_gain_guard(parent,x,y,*,margin=.5,parent_cap=2.):
 m,info=fit_gain_anchor(parent,x,y,alpha=1.);m.meta[KEY]={'margin':margin,'parent_cap':parent_cap}
 return enable_toluene_gain_guard(m),{'strategy':'uncertain_toluene_only_grouped_gain_evidence','head':info,'margin':margin,'parent_cap':parent_cap,'non_toluene_parent_labels_unchanged':True}
