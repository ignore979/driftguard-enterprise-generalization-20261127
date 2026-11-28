"""Preserve parent labels except strongly contradicted Acetaldehyde-to-Ethanol calls."""
import numpy as np
from zhixun.stage_calibration import CalibratedGasModel
from zhixun.gas_gain_anchor import KEY as ANCHOR,fit_gain_anchor,enable_gain_anchor,GainAnchorModel
KEY='dg_gas_ethanol_pair_guard_v1'
def pair_scores(base,proposal,source,target,*,margin=1.,parent_cap=10.):
 if not np.isfinite([margin,parent_cap]).all() or margin<0 or parent_cap<=0 or source==target:raise ValueError('Invalid pair evidence')
 other=np.max(np.delete(base,source,axis=1),axis=1)
 old_margin=np.log(np.maximum(base[:,source],1e-300))-np.log(np.maximum(other,1e-300))
 evidence=np.log(np.maximum(proposal[:,target],1e-300))-np.log(np.maximum(proposal[:,source],1e-300))
 mask=(base.argmax(axis=1)==source)&(proposal.argmax(axis=1)==target)&(old_margin<=parent_cap)&(evidence>=margin)
 out=base.copy();out[mask]=proposal[mask];return out,mask
class EthanolPairGuard(GainAnchorModel):
 def predict(self,x):
  base=CalibratedGasModel.predict(self,x)
  if not len(x):return base
  s=self.meta['classes'].index('Acetaldehyde');t=self.meta['classes'].index('Ethanol');mask=base.argmax(axis=1)==s
  if not np.any(mask):return base
  proposal=GainAnchorModel.predict(self,x[mask]);p=self.meta[KEY];out=base.copy();out[mask]=pair_scores(base[mask],proposal,s,t,**p)[0];return out
def enable_ethanol_pair_guard(model):
 if KEY not in model.meta:return model
 p=model.meta[KEY]
 if set(p)!={'margin','parent_cap'} or not np.isfinite([p['margin'],p['parent_cap']]).all() or not 0<=p['margin']<=10 or not 0<p['parent_cap']<=10:raise ValueError('Invalid pair guard')
 if model.meta[ANCHOR]['alpha']!=1.:raise ValueError('Pair guard requires full contrary-head evidence')
 enable_gain_anchor(model);model.__class__=EthanolPairGuard;return model
def fit_ethanol_pair_guard(parent,x,y,*,margin=1.,parent_cap=10.):
 m,info=fit_gain_anchor(parent,x,y,alpha=1.);m.meta[KEY]={'margin':margin,'parent_cap':parent_cap}
 return enable_ethanol_pair_guard(m),{'strategy':'Acetaldehyde_to_Ethanol_only_with_grouped_gain_evidence','head':info,'margin':margin,'parent_cap':parent_cap,'all_other_parent_labels_unchanged':True}
