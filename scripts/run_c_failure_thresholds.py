"""Train-engine-only calibration of failure probabilities; reuse fitted heads exactly."""
from pathlib import Path
from datetime import UTC,datetime
import copy,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_generalization_study import checks
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.c_failure_guard import enable_failure_guard,KEY,risk_features
from zhixun.generalization_readout import GeneralizationReadoutModel
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
SOURCE=ROOT/'artifacts/c-study-failure-guard-20261127T134704'
RECIPES={f'q{q:g}-s{s:g}':dict(threshold=q,strength=s) for q in (.5,.65) for s in (.25,.5)}
def clone(m,p):
    c=copy.deepcopy(m);c.meta[KEY].update(p);return enable_failure_guard(c)
def parent(m):
    c=copy.deepcopy(m);c.meta.pop(KEY);c.__class__=GeneralizationReadoutModel;return c
def main():
    official=load_model(ROOT/'data/C/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',official,'C') for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata('C','train'),metadata('C','validation');ts,vs=stages('C',rows('C','train')),stages('C',rows('C','validation'))
    assign={}
    for s in np.unique(ts):
        keys=sorted(set(tg[ts==s]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
        for i,k in enumerate(keys):assign[k]=i%5
    folds=np.array([assign[k] for k in tg])
    study=ROOT/'artifacts'/f'c-study-failure-threshold-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'seed':43,'task':'C','code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/c_failure_guard.py'),'data':verify_inputs('C',ROOT),
      'recipes':RECIPES,'scope':'threshold calibration on training engine folds0/1; reserved historical fold4 check; frozen public',
      'comparison':'same fitted 80-tree classifier, earlier .9 threshold made no corrections; thresholds selected only on training-side engines',
      'adoption_conditions':'same strict main/NASA/near/long/worst gates on both selection folds, reserved fold4 and public',
      'reserved_fold_is_new_independent_dataset':False,'hidden_fit_rows':0,'validation_fit_rows':0,'new_annotations':0,
      'prior_replay_source':str(SOURCE)}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def selection(folder,rec):
        evidence=[];passes={n:[] for n in RECIPES};scores={n:[] for n in RECIPES}
        for i in (0,1):
            mask=folds==i;held=subset(tr,mask);p=SOURCE/f'C-failure-engine-selection/fold_{i}_guard.npz'
            m=enable_failure_guard(load_model(p));base=parent(m);ref=measured('C',base,held,tg[mask],ts[mask]);q=m.failure_guard.predict(risk_features(m,held.x),num_threads=1)
            stats={}
            for n,r in RECIPES.items():
                c=clone(m,r);v=measured('C',c,held,tg[mask],ts[mask]);g=checks('C',ref,v);passes[n].append(g['pass'])
                scores[n].append(v['overall']['rmse']/ref['overall']['rmse']+.15*np.log1p(v['overall']['nasa_reference_sum']/ref['overall']['nasa_reference_sum']))
                stats[n]={'metrics':v,'gate':g};rec.log(i,scalar_points(v,f'fold_{i}/{n}'))
                print('CV',i,n,'rmse',v['overall']['rmse'],'nasa',v['overall']['nasa_reference_sum'],'pass',g['pass'],flush=True)
            evidence.append({'fold':i,'reference':ref,'candidates':stats,'source_sha256':digest(p),'failure_probability_quantiles':np.quantile(q,[0,.5,.9,.99,1]).tolist()})
        gates={n:all(v) for n,v in passes.items()};ranking=sorted(RECIPES,key=lambda n:(not gates[n],float(np.mean(scores[n]))))
        return {'folds':evidence,'gates':gates,'ranking':ranking}
    selected=record(study,'C-failure-threshold-selection',config,selection);frozen=selected['ranking'][0]
    write_json(study/'frozen_recipe.json',{'name':frozen,'parameters':RECIPES[frozen]})
    def assess(folder,rec,public=False):
        if public:
            m=enable_failure_guard(load_model(SOURCE/'C-failure-fixed-public/checkpoint.npz'));data,groups,stage=va,vg,vs
        else:
            mask=folds==4;m=enable_failure_guard(load_model(SOURCE/'C-failure-fresh-engine-confirmation/checkpoint.npz'));data,groups,stage=subset(tr,mask),tg[mask],ts[mask]
        base=parent(m);ref=measured('C',base,data,groups,stage);candidate=clone(m,RECIPES[frozen]);candidate.save(folder/'checkpoint.npz')
        restored=enable_failure_guard(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(restored.predict(data.x),candidate.predict(data.x))
        v=measured('C',restored,data,groups,stage);g=checks('C',ref,v);g['checks']['training_selection']=selected['gates'][frozen]
        if public:g['checks']['reserved_confirmation']=confirmed['gate']['pass']
        g['pass']=all(g['checks'].values());count=int(np.sum(restored.predict(data.x)!=base.predict(data.x)))
        rec.log(0,scalar_points(ref,'parent'));rec.log(1,{**scalar_points(v,'candidate'),'corrected_rows':count,'decision/adopted':int(g['pass'])})
        print('PUBLIC' if public else 'CONFIRM',frozen,v['overall'],'corrected',count,'GATE',g,flush=True)
        return {'reference':ref,'candidate':v,'gate':g,'corrected_rows':count,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
    confirmed=record(study,'C-failure-reserved-confirmation',{**config,'frozen':frozen},lambda f,r:assess(f,r))
    record(study,'C-failure-threshold-public',{**config,'frozen':frozen},lambda f,r:assess(f,r,True));print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
