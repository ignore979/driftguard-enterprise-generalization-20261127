"""Suppress a parent Toluene call only when density and transient views both disagree."""
import copy
import numpy as np
from zhixun.stage_calibration import CalibratedGasModel
from zhixun.gas_density import KEY as DENSITY_KEY,DensityGasModel,fit_density,enable_density
from zhixun.gas_block_readout import KEY as BLOCK_KEY,BlockGasModel,fit_block,enable_block
KEY='dg_gas_consensus_v3'

class ConsensusGasModel(BlockGasModel):
    def predict(self,x):
        parent=CalibratedGasModel.predict(self,x)
        if not len(x):return parent
        density=DensityGasModel.predict(self,x);transient=BlockGasModel.predict(self,x)
        p=self.meta[KEY];i=self.meta['classes'].index('Toluene')
        def contrary(prob):
            other=np.max(np.delete(prob,i,axis=1),axis=1)
            return np.log(np.maximum(other,1e-100))-np.log(np.maximum(prob[:,i],1e-100))>p['margin']
        mask=(parent.argmax(axis=1)==i)&contrary(density)&contrary(transient)
        probability=parent.copy();probability[mask,i]*=np.exp(-p['penalty'])
        return probability/probability.sum(axis=1,keepdims=True)

def enable_consensus(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta['profile']!='A' or not 0<p['penalty']<=10 or not 0<=p['margin']<=5:raise ValueError('Invalid gas consensus')
    enable_density(model);enable_block(model);model.__class__=ConsensusGasModel;return model

def fit_consensus(parent,x,y,*,block_share=.5,penalty=2.,margin=1.):
    density,_=fit_density(parent,x,y,alpha=1.,shrink=.5,toluene_only=True)
    block,_=fit_block(parent,x,y,mode='transient-shape',share=block_share,ridge=.03)
    model=copy.deepcopy(parent);model.meta[DENSITY_KEY]=density.meta[DENSITY_KEY];model.meta[BLOCK_KEY]=block.meta[BLOCK_KEY]
    model.meta[KEY]={'block_share':block_share,'penalty':penalty,'margin':margin}
    return enable_consensus(model),{'strategy':'toluene_density_and_transient_consensus','fit_rows':len(y),
                                  'block_share':block_share,'penalty':penalty,'margin':margin,'seed':43,
                                  'all_non_toluene_parent_labels_unchanged':True}
