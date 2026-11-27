"""Small train-only physical-neighbor RUL readout with the confirmed failure guard retained."""
import copy
import json
import numpy as np
from zhixun.vendor.model import Model
from zhixun.stage_calibration import SAFETY_KEY,BearingSafetyModel
from zhixun.phase2_models import physical_features
KEY='dg_bearing_neighbor_v3'

def transform(x,p):
    z=np.arcsinh(x[:,p['columns']]/np.asarray(p['raw_scale']))
    return np.clip((z-np.asarray(p['center']))/np.asarray(p['scale']),-20,20)

class NeighborBearingModel(BearingSafetyModel):
    def predict(self,x):
        base=BearingSafetyModel.predict(self,x)
        if not len(x):return base
        p=self.meta[KEY];z=transform(x,p);anchors=np.asarray(p['anchors']);targets=np.asarray(p['targets']);pred=[]
        for start in range(0,len(x),512):
            q=z[start:start+512];distance=np.maximum(np.sum(q*q,axis=1)[:,None]+np.sum(anchors*anchors,axis=1)[None,:]-2*q@anchors.T,0)
            nearest=np.argpartition(distance,p['neighbors']-1,axis=1)[:,:p['neighbors']]
            local=np.take_along_axis(distance,nearest,axis=1);weights=1/np.maximum(local,.05)
            pred.append(np.sum(weights*targets[nearest],axis=1)/weights.sum(axis=1))
        raw=np.concatenate(pred)
        q=self.failure_booster.predict(physical_features(self,x),num_threads=1);s=self.meta[SAFETY_KEY]
        risk=np.clip((q-s['threshold'])/(1-s['threshold']),0,1)
        guarded=np.maximum(0,raw-s['strength']*risk*np.maximum(raw-100,0))
        return (1-p['share'])*base+p['share']*guarded

def enable_neighbor(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY];d=len(p['columns']);n=len(p['anchors'])
    if model.meta['profile']!='B' or SAFETY_KEY not in model.meta or not 0<p['share']<=1 or not 1<=p['neighbors']<=n<=512:
        raise ValueError('Invalid neighbor head')
    for key,shape in [('raw_scale',(d,)),('center',(d,)),('scale',(d,)),('anchors',(n,d)),('targets',(n,))]:
        a=np.asarray(p[key])
        if a.shape!=shape or not np.isfinite(a).all() or key in ('raw_scale','scale') and np.any(a<=0):raise ValueError('Invalid neighbor state')
    if not all(type(i) is int and 0<=i<len(model.mean) for i in p['columns']) or n*d+model.meta['parameter_count']>=100000:
        raise ValueError('Neighbor model exceeds parameter or feature budget')
    model.__class__=NeighborBearingModel;return model

def fit_neighbor(parent,x,y,*,groups,neighbors=16,share=.5,feature_mode='physical'):
    if SAFETY_KEY not in parent.meta or len(groups)!=len(y):raise ValueError('Expected a confirmed failure head and training-only group weights')
    names=('rms','band1_energy_0_2k','band2_energy_2k_6k','band3_energy_6k_12k','kurtosis','crest_factor','spectral_centroid','dominant_freq')
    columns=[i for i,path in enumerate(parent.meta['paths']) if feature_mode=='full' or json.loads(path)[-1][1] in names]
    if not columns:raise ValueError('Physical neighbor schema not found')
    selected=[]
    for group in sorted(set(groups)):
        local=np.flatnonzero(groups==group);local=local[np.argsort(y[local])]
        take=min(len(local),384//len(set(groups)))
        selected.extend(local[np.linspace(0,len(local)-1,take).round().astype(int)].tolist())
    selected=np.array(sorted(set(selected)))
    p={'columns':columns,'raw_scale':np.maximum(np.median(np.abs(x[:,columns]),axis=0),1e-6).tolist(),
       'center':[0.]*len(columns),'scale':[1.]*len(columns),'neighbors':neighbors,'share':share,'feature_mode':feature_mode}
    raw=np.arcsinh(x[:,columns]/np.asarray(p['raw_scale']));p['center']=np.median(raw,axis=0).tolist();p['scale']=np.maximum(raw.std(axis=0),.01).tolist()
    p['anchors']=transform(x[selected],p).tolist();p['targets']=y[selected].tolist()
    model=copy.deepcopy(parent);model.meta[KEY]=p
    return enable_neighbor(model),{'strategy':'train_only_physical_neighbors','fit_rows':len(y),'anchors':len(selected),
                                  'neighbors':neighbors,'share':share,'feature_mode':feature_mode,'seed':42,
                                  'native_parent_and_failure_guard_preserved':True,'inference_uses_group_or_time_ids':False}
