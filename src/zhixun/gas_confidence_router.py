"""Keep the confirmed gas head unless a more confident alternative resolves ambiguity."""
import copy
import numpy as np
from zhixun.a_gas_runtime import GasReadout,HEAD_KEY
from zhixun.stage_calibration import GAS_KEY,CalibratedGasModel
from zhixun.gas_tangent_readout import fit_tangent
KEY='dg_gas_confidence_router_v1'
class ConfidenceGasModel(CalibratedGasModel):
    def predict(self,x):
        old=CalibratedGasModel.predict(self,x);p=self.meta[KEY];cal=self.meta[GAS_KEY]
        logits=(1-cal['share'])*self.forward(self.normalized(x))[1]+cal['share']*self.routing_readout.logits(x)+np.asarray(cal['bias'])
        logits-=logits.max(axis=1,keepdims=True);new=np.exp(logits);new/=new.sum(axis=1,keepdims=True)
        ordered=np.sort(old,axis=1);margin=ordered[:,-1]-ordered[:,-2]
        select=(margin<p['maximum_parent_margin'])&(new.max(axis=1)>old.max(axis=1)+p['confidence_advantage'])
        return np.where(select[:,None],new,old)
def enable_router(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta.get('profile')!='A' or not 0<p['maximum_parent_margin']<=1 or not 0<=p['confidence_advantage']<1:raise ValueError('Invalid routing settings')
    from zhixun.a_gas_runtime import enable_gas_head
    other=copy.deepcopy(model);other.meta[HEAD_KEY]=p['head'];enable_gas_head(other)
    model.routing_readout=other.gas_readout;model.__class__=ConfidenceGasModel;return model
def fit_router(parent,x,y,*,maximum_parent_margin=.5,confidence_advantage=.1):
    if maximum_parent_margin not in (.2,.5,.8) or confidence_advantage not in (0.,.1):raise ValueError('Invalid router fit')
    alternative,info=fit_tangent(parent,x,y,strength=.01,stress=.12)
    model=copy.deepcopy(parent);model.meta[KEY]={'maximum_parent_margin':maximum_parent_margin,'confidence_advantage':confidence_advantage,'head':copy.deepcopy(alternative.meta[HEAD_KEY]),'seed':42}
    return enable_router(model),{'strategy':'parent_uncertainty_and_alternative_confidence_gated_tangent','maximum_parent_margin':maximum_parent_margin,'confidence_advantage':confidence_advantage,'alternative_fit':info,'native_parameters_scaler_adam_preserved':True,'fit_rows':len(y)}
