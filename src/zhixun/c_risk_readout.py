"""Fit the deployed shrunk RUL prediction, with bounded NASA-sensitive curvature."""
import base64,copy,hashlib,zlib
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_boost_runtime import enable_bounded_boost
from zhixun.generalization_readout import KEY,LIMIT,features,correction,enable_readout
def fit_risk_readout(parent,x,y,groups,*,asymmetry=.002,balanced=False):
    if parent.meta.get('profile')!='C' or asymmetry not in (0.,.002,.02) or len(groups)!=len(y):raise ValueError('Invalid deployed-loss readout')
    base=copy.deepcopy(parent);base.meta.pop(KEY,None)
    if hasattr(base,'generalization_booster'):del base.generalization_booster
    base.__class__=Model;enable_bounded_boost(base)
    p={'task':'C','feature_mode':'condition','target':'residual','share':.5,'guard_near':False,'cap':None,'up_ceiling':250.,'construction_stage':'final_with_control'}
    from zhixun.c_round_model import OPERATING_SETTING
    col=base.meta['paths'].index(OPERATING_SETTING);regime=np.rint(x[:,col]).astype(int)
    def spec(a):return {'center':np.median(a,axis=0).tolist(),'scale':np.maximum(a.std(axis=0),1e-6).tolist()}
    p['conditions']={str(g):spec(x[regime==g]) for g in np.unique(regime)};p['fallback']=spec(x)
    before=base.predict(x);z=features(base,x,p,before);weight=np.ones(len(y))
    if balanced:
        _,ix,count=np.unique(groups,return_inverse=True,return_counts=True);weight=.25+.75*len(y)/(len(count)*count[ix])
    weight/=weight.mean()
    def objective(raw,dataset):
        predicted=correction(before,raw,p);error=predicted-y
        exponent=np.minimum(np.where(error>0,error/10,-error/13),12.)
        slope=np.where(error>0,.1,-1/13)
        derivative=np.where((raw<=np.maximum(250-before,0)/.5)&(before+.5*raw>=0),.5,0.)
        gradient=(2*error+asymmetry*np.exp(exponent)*slope)*derivative*weight
        hessian=(2+asymmetry*np.exp(exponent)*slope*slope)*derivative*derivative*weight
        return gradient,np.maximum(hessian,1e-6)
    import lightgbm as lgb
    settings={'objective':objective,'verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,'force_col_wise':True,'num_leaves':31,'max_depth':7,'min_data_in_leaf':100,'learning_rate':.05,'lambda_l2':20.,'max_bin':127}
    booster=lgb.train(settings,lgb.Dataset(z,label=y),num_boost_round=240)
    native=booster.model_to_string().encode()
    if len(native)>LIMIT:raise ValueError('Risk readout exceeds state budget')
    p.update(state=base64.b64encode(zlib.compress(native)).decode(),sha256=hashlib.sha256(native).hexdigest(),deployed_loss={'asymmetry':asymmetry,'balanced':balanced,'exponent_training_clip':12.})
    base.meta[KEY]=p
    return enable_readout(base),{'strategy':'deployed_half_share_MSE_plus_NASA_curvature','asymmetry':asymmetry,'balanced':balanced,'exponent_training_clip':12.,'evaluation_exponents_unclipped':True,'fit_rows':len(y),'seed':42,'trees':booster.num_trees(),'native_parameters_scaler_adam_preserved':True}
