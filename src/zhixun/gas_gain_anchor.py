"""Bound a grouped-gain readout around the deployed train-only gas logits."""
import copy
import numpy as np
from zhixun.a_gas_runtime import HEAD_KEY,GasReadout,enable_gas_head
from zhixun.stage_calibration import GAS_KEY,CalibratedGasModel,enable_calibration
from zhixun.gas_gain_scheme import fit_gain_scheme
KEY='dg_gas_gain_anchor_v1'
def _head(d):
 return GasReadout(**{k:np.asarray(d[k],dtype=float) for k in ('scale','center','spread','coefficients')},temperature=float(d['temperature']))
class GainAnchorModel(CalibratedGasModel):
 def predict(self,x):
  p=self.meta[KEY];alpha=p['alpha']
  if alpha==0:return CalibratedGasModel.predict(self,x)
  original=self.forward(self.normalized(x))[1];base=self.meta[GAS_KEY];new=p['calibration']
  a=(1-base['share'])*original+base['share']*self.gas_readout.logits(x)+np.asarray(base['bias'])
  b=(1-new['share'])*original+new['share']*self.anchor_gain_readout.logits(x)+np.asarray(new['bias'])
  z=(1-alpha)*a+alpha*b;z-=z.max(axis=1,keepdims=True);v=np.exp(z);return v/v.sum(axis=1,keepdims=True)
def enable_gain_anchor(model):
 if KEY not in model.meta:return model
 p=model.meta[KEY]
 if model.meta['profile']!='A' or not np.isfinite(p['alpha']) or not 0<=p['alpha']<=1:raise ValueError('Invalid gain anchor')
 probe=copy.deepcopy(model);probe.meta[HEAD_KEY]=p['head'];probe.meta[GAS_KEY]=p['calibration'];probe.meta.pop(KEY,None)
 enable_gas_head(probe);enable_calibration(probe)
 model.anchor_gain_readout=_head(p['head']);model.__class__=GainAnchorModel;return model
def fit_gain_anchor(parent,x,y,*,alpha=.25):
 if not np.isfinite(alpha) or not 0<=alpha<=1:raise ValueError('Invalid anchor share')
 proposal,info=fit_gain_scheme(parent,x,y,noise=.02,group_size=16,symmetric=True,share=.85)
 model=copy.deepcopy(parent);model.meta[KEY]={'alpha':alpha,'head':copy.deepcopy(proposal.meta[HEAD_KEY]),'calibration':copy.deepcopy(proposal.meta[GAS_KEY])}
 return enable_gain_anchor(model),{'strategy':'deployed_logits_with_bounded_grouped_gain_readout','alpha':alpha,'proposal':info}
