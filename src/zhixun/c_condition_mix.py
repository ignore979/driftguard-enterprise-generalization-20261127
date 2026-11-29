"""Frozen train-OOF condition mixtures retain the confirmed RUL head as an anchor."""
import copy,base64,zlib,hashlib
import numpy as np
from zhixun.generalization_readout import KEY as READOUT_KEY,LIMIT,features,correction,base_predict,GeneralizationReadoutModel
from zhixun.c_round_model import OPERATING_SETTING
from zhixun.c_risk_readout import fit_risk_readout
KEY='dg_c_condition_mix_v1'
class ConditionMixtureModel(GeneralizationReadoutModel):
    def predict(self,x):
        old=GeneralizationReadoutModel.predict(self,x)
        if not len(old):return old
        p=self.meta[KEY];anchor=base_predict(self,x);head=p['alternative']
        raw=self.mixture_booster.predict(features(self,x,head,anchor),num_threads=1)
        if raw.shape!=old.shape or not np.isfinite(raw).all():raise ValueError('Invalid condition alternative')
        new=correction(anchor,raw,head);regime=np.rint(x[:,self.meta['paths'].index(OPERATING_SETTING)]).astype(int)
        weight=np.array([p['weights'].get(str(k),0.) for k in regime])
        return old+weight*(new-old)
def enable_condition_mix(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta.get('profile')!='C' or READOUT_KEY not in model.meta or not isinstance(p['weights'],dict) or not p['weights'] or any(not np.isfinite(v) or not 0<=v<=1 for v in p['weights'].values()):raise ValueError('Invalid condition mixture')
    from zhixun.generalization_readout import enable_readout
    shadow=copy.deepcopy(model);shadow.meta.pop(KEY);shadow.meta[READOUT_KEY]=p['alternative'];enable_readout(shadow)
    model.mixture_booster=shadow.generalization_booster;model.__class__=ConditionMixtureModel;return model
def attach_condition_mix(parent,alternative,weights):
    if KEY in parent.meta or parent.meta.get('profile')!='C':raise ValueError('Invalid mixture parent')
    for name in ('params','first','second'):
        for k,v in getattr(parent,name).items():np.testing.assert_array_equal(v,getattr(alternative,name)[k])
    np.testing.assert_array_equal(parent.mean,alternative.mean);np.testing.assert_array_equal(parent.scale,alternative.scale)
    model=copy.deepcopy(parent);model.meta[KEY]={'weights':dict(weights),'alternative':copy.deepcopy(alternative.meta[READOUT_KEY]),'fit_scope':'training_OOF_frozen_before_separate_device_confirmation_and_public','seed':42}
    return enable_condition_mix(model)
