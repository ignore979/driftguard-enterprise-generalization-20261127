"""Input-only healthy-life shrinkage against overconfident unseen-bearing underestimation."""
import copy
import numpy as np
from zhixun.stage_calibration import SAFETY_KEY,BearingSafetyModel
from zhixun.phase2_models import physical_features
KEY='dg_bearing_healthy_prior_v3'

class HealthyPriorModel(BearingSafetyModel):
    def predict(self,x):
        base=BearingSafetyModel.predict(self,x)
        if not len(base):return base
        p=self.meta[KEY];q=self.failure_booster.predict(physical_features(self,x),num_threads=1)
        confidence=np.clip(1-q/p['failure_threshold'],0,1)
        shift=np.minimum(p['cap'],np.maximum(p['prior']-base,0))
        if p.get('activation_floor',0)>0:confidence*=np.clip((base-p['activation_floor'])/100.,0,1)
        delta=p['share']*confidence*shift
        if p.get('up_ceiling') is not None:delta=np.minimum(delta,np.maximum(p['up_ceiling']-base,0.))
        return base+delta

def enable_prior(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta['profile']!='B' or SAFETY_KEY not in model.meta or not 0<p['share']<=1 or not 0<p['failure_threshold']<1:
        raise ValueError('Invalid healthy prior schema')
    if not np.isfinite([p['prior'],p['cap']]).all() or min(p['prior'],p['cap'])<=0:raise ValueError('Invalid healthy prior range')
    model.__class__=HealthyPriorModel;return model

def fit_prior(parent,x,y,*,quantile=.5,share=.5,failure_threshold=.05,safety_strength=.75,activation_floor=0.,up_ceiling=None):
    if SAFETY_KEY not in parent.meta or np.sum(y>=100)<10:raise ValueError('Healthy prior needs a confirmed safety head')
    model=copy.deepcopy(parent);model.meta[SAFETY_KEY]['strength']=safety_strength
    prior=float(np.quantile(y[y>=100],quantile))
    model.meta[KEY]={'prior':prior,'cap':800.,'share':share,'failure_threshold':failure_threshold,
                    'quantile':quantile,'fit_rows':len(y),'activation_floor':activation_floor,'up_ceiling':up_ceiling}
    return enable_prior(model),{'strategy':'low_failure_probability_healthy_life_prior','fit_rows':len(y),
                               'prior':prior,'quantile':quantile,'share':share,'failure_threshold':failure_threshold,
                               'safety_strength':safety_strength,'cap':800.,'activation_floor':activation_floor,'up_ceiling':up_ceiling,'tree_and_native_parent_preserved':True}
