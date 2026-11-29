"""Resume native Adam, then refit every downstream head on fitting engines only."""
import copy,math,time
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_model import engine_weights,fit_epoch
from zhixun.c_round_model import OPERATING_SETTING
from zhixun.c_boost_runtime import HEAD_KEY as BOOST_KEY,fit_bounded_boost
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.generalization_readout import KEY as READOUT_KEY,fit_readout

def fit_native_continuation(parent,x,y,groups,*,epochs=5,rate=.0001,near_weight=2.,tail_weight=.2,balanced=True):
    if parent.meta.get('profile')!='C' or not 1<=epochs<=10 or not 0<rate<=.001 or len(groups)!=len(y):raise ValueError('Invalid native continuation')
    model=copy.deepcopy(parent);model.meta.pop(READOUT_KEY,None);model.meta.pop(BOOST_KEY,None)
    for name in ('generalization_booster','booster'):
        if hasattr(model,name):delattr(model,name)
    model.__class__=Model
    before={'epochs':model.meta['epochs'],'steps':model.meta['steps'],'hidden':model.meta['hidden']}
    col=model.meta['paths'].index(OPERATING_SETTING);regimes=np.rint(x[:,col]).astype(int)
    weights=engine_weights(groups,regimes) if balanced else np.ones(len(y))
    model.meta['learning_rate']=rate;losses=[];start=time.process_time()
    for _ in range(epochs):losses.append(fit_epoch(model,x,y,weights,near_weight=near_weight,tail_weight=tail_weight))
    native_cpu=time.process_time()-start
    model,boost=fit_bounded_boost(model,x,y,deadline=math.inf)
    risk=risk_calibrate(model,x,y,time.monotonic()+120)
    model,head=fit_readout(model,x,y,feature_mode='condition',target='residual',share=.5,trees=240,min_leaf=100)
    model.meta[READOUT_KEY]['up_ceiling']=250.;model.meta[READOUT_KEY]['construction_stage']='final_with_control'
    info={'strategy':'native_Adam_engine_balanced_asymmetric_then_all_heads_refit','epochs':epochs,'rate':rate,'near_weight':near_weight,'tail_weight':tail_weight,'balanced':balanced,'seed':model.meta['seed'],'before':before,'after':{'epochs':model.meta['epochs'],'steps':model.meta['steps']},'fit_rows':len(y),'native_loss':losses,'native_cpu_seconds':native_cpu,'bounded_boost':boost,'risk_calibration':risk,'readout':head,'normalization_preserved':True,'optimizer_reset':False}
    model.meta['dg_native_continuation_v1']={k:info[k] for k in ('epochs','rate','near_weight','tail_weight','balanced','seed')}
    return model,info
