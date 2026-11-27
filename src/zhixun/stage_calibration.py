"""Small gas gain-robust calibration and input-only bearing failure safety head."""
import base64
import copy
import hashlib
import json
import zlib
import numpy as np
from zhixun.vendor.model import Model
from zhixun.a_gas_runtime import fit_gas_head,GasReadoutModel
from zhixun.phase2_models import physical_features

GAS_KEY='dg_gas_stage_calibration_v1'
SAFETY_KEY='dg_bearing_safety_v1'

class CalibratedGasModel(GasReadoutModel):
    def predict(self,x):
        p=self.meta[GAS_KEY]
        original=self.forward(self.normalized(x))[1]
        logits=(1-p['share'])*original+p['share']*self.gas_readout.logits(x)+np.asarray(p['bias'])
        logits-=logits.max(axis=1,keepdims=True)
        prob=np.exp(logits)
        return prob/prob.sum(axis=1,keepdims=True)

class BearingSafetyModel(Model):
    def predict(self,x):
        base=Model.predict(self,x);p=self.meta[SAFETY_KEY]
        if not len(base):return base
        q=self.failure_booster.predict(physical_features(self,x),num_threads=1)
        if np.any((q<0)|(q>1)) or not np.isfinite(q).all():raise ValueError('Invalid failure probability')
        risk=np.clip((q-p['threshold'])/(1-p['threshold']),0,1)
        return np.maximum(0.,base-p['strength']*risk*np.maximum(base-100.,0))

def enable_calibration(model):
    if GAS_KEY in model.meta:
        p=model.meta[GAS_KEY]
        if model.meta['profile']!='A' or not 0<=p['share']<=1 or len(p['bias'])!=6 or not np.isfinite(p['bias']).all():
            raise ValueError('Invalid gas calibration')
        model.__class__=CalibratedGasModel
    if SAFETY_KEY in model.meta:
        p=model.meta[SAFETY_KEY]
        if model.meta['profile']!='B' or not 0<=p['threshold']<1 or not 0<p['strength']<=1:
            raise ValueError('Invalid bearing safety settings')
        if len(p['state'])>3*1024*1024:raise ValueError('Safety head exceeds byte budget')
        dec=zlib.decompressobj();native=dec.decompress(base64.b64decode(p['state'],validate=True),3*1024*1024)
        if not dec.eof or dec.unused_data or hashlib.sha256(native).hexdigest()!=p['sha256']:
            raise ValueError('Invalid safety state digest')
        import lightgbm as lgb
        model.failure_booster=lgb.Booster(model_str=native.decode())
        if model.failure_booster.num_feature()!=physical_features(model,np.zeros((1,len(model.mean)))).shape[1]:
            raise ValueError('Invalid safety feature schema')
        model.__class__=BearingSafetyModel
    return model

def fit_gas_calibration(parent,x,y,*,noise=.0,share=.85,toluene_penalty=.5):
    model=copy.deepcopy(parent)
    if np.any(np.bincount(y,minlength=6)<3):
        return enable_calibration(model),{'strategy':'insufficient_real_class_support_retained_readout','original_training_rows':len(x)}
    if noise:
        rng=np.random.default_rng(42)
        augmented=[x]
        for _ in range(6):
            # Derived authorized training samples only. Each gain is constant
            # across a virtual batch, simulating measurement calibration drift.
            gain=np.exp(rng.normal(0,noise,size=x.shape[1]))
            augmented.append(x*gain)
        ax=np.concatenate(augmented);ay=np.tile(y,len(augmented))
        model,_=fit_gas_head(model,ax,ay)
    bias=np.zeros(6);bias[model.meta['classes'].index('Toluene')]=-toluene_penalty
    model.meta[GAS_KEY]={'share':share,'bias':bias.tolist(),'noise':noise,'toluene_penalty':toluene_penalty,'seed':42}
    return enable_calibration(model),{'strategy':'gas_gain_calibration','noise':noise,'share':share,
                                     'toluene_penalty':toluene_penalty,'derived_rows':len(x)*(7 if noise else 1),
                                     'original_training_rows':len(x),'seed':42}

def fit_bearing_safety(parent,x,y,*,threshold=.75,strength=.75):
    import lightgbm as lgb
    label=(y<100).astype(float)
    booster=lgb.train({'objective':'binary','verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,'force_col_wise':True,
                       'learning_rate':.04,'num_leaves':15,'max_depth':5,'min_data_in_leaf':50,'lambda_l2':40.,'max_bin':63},
                      lgb.Dataset(physical_features(parent,x),label=label),num_boost_round=160)
    native=booster.model_to_string().encode();model=copy.deepcopy(parent)
    model.meta[SAFETY_KEY]={'threshold':threshold,'strength':strength,'sha256':hashlib.sha256(native).hexdigest(),
                           'state':base64.b64encode(zlib.compress(native)).decode()}
    return enable_calibration(model),{'strategy':'bearing_failure_safety','threshold':threshold,'strength':strength,
                                     'fit_rows':len(y),'positive_rows':int(label.sum()),'seed':42}
