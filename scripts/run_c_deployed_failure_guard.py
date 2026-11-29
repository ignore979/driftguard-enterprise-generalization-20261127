"""Registered native continuation; repeated device CV, frozen confirmation, fixed public."""
from pathlib import Path
from datetime import UTC,datetime
import os,sys,json,subprocess,hashlib,time,copy
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_generalization_study import controls,checks
from run_takeover_study import record,metadata,scalar_points
from run_c_efficient_recovery import build
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.c_deployed_failure_guard import fit_failure_guard,enable_failure_guard
RECIPES={f'failure-guard-t{t}-s{s}':dict(threshold=t,strength=s) for t in (.75,.9,.97) for s in (.1,.25)}

def main():
    official=load_model(ROOT/'data/C/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',official,'C') for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata('C','train'),metadata('C','validation');ts,vs=stages('C',rows('C','train')),stages('C',rows('C','validation'));assign={}
    for source in np.unique(ts):
        keys=sorted(set(tg[ts==source]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
        for i,k in enumerate(keys):assign[k]=i%5
    folds=np.array([assign[k] for k in tg]);cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));parents=ROOT/'artifacts/c-study-generalization-20261126T140131/C-train-CV'
    study=ROOT/'artifacts'/f'c-study-failure-guard-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/c_deployed_failure_guard.py'),'data':verify_inputs('C',ROOT),'recipes':RECIPES,'sampler_control':cfg['sampler_checkpoint_path'],
      'comparison':'same-parent 240-tree control versus exact deployed-half-share MSE objective plus input-only near-failure confidence guard; no hidden data',
      'selection':'cached train-only engine folds0/1; freeze two; fit new parent on source-stratified engine fold3; unchanged fixed public; development folds have been used previously',
      'adoption_conditions':'strict main RMSE improvement; MAE,NASA,near<50 RMSE/P95,worst condition/source and long-life RMSE nonregression in each selection fold, confirmation and public',
      'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'capacity_limit':128,'optimizer_reset':False,'native_training_in_this_arm':False,'training_exponent_clip':12,'evaluation_NASA_unclipped':True}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def selection(folder,rec):
        evidence=[];scores={n:[] for n in RECIPES};gates={n:[] for n in RECIPES}
        for i in (0,1):
            mask=folds==i;fit,held=subset(tr,~mask),subset(tr,mask);assert not set(tg[mask])&set(tg[~mask]);p=parents/f'fold_{i}_parent.npz';base=load_model(p)
            control,_,cpu=build(base,fit,dict(trees=240,min_leaf=100));ref=measured('C',control,held,tg[mask],ts[mask]);candidates={};rec.log(i,scalar_points(ref,f'fold{i}/reference'))
            for n,r in RECIPES.items():
                start=time.process_time();m,info=fit_failure_guard(base,fit.x,fit.y,tg[~mask],**r);cost=time.process_time()-start
                v=measured('C',m,held,tg[mask],ts[mask]);g=checks('C',ref,v);scores[n].append(v['overall']['rmse']/ref['overall']['rmse']+.1*np.log1p(v['overall']['nasa_reference_sum']/ref['overall']['nasa_reference_sum']));gates[n].append(g['pass'])
                candidates[n]={'metrics':v,'gate':g,'fit':info,'cpu_seconds':cost};rec.log(i,{**scalar_points(v,f'fold{i}/{n}'),f'fold{i}/{n}/cpu_seconds':cost})
                print('CV',i,n,'RMSE',v['overall']['rmse'],'NASA',v['overall']['nasa_reference_sum'],'PASS',g['pass'],flush=True)
            evidence.append({'fold':i,'parent_sha256':digest(p),'reference':ref,'reference_fit_cpu':cpu,'candidates':candidates,'held_engines':sorted(set(tg[mask]))});write_json(folder/'progress.json',evidence)
        ranking=sorted(RECIPES,key=lambda n:(not all(gates[n]),np.mean(scores[n])));frozen=ranking[:2];write_json(folder/'frozen_before_confirmation.json',frozen)
        return {'folds':evidence,'gates':{n:all(v) for n,v in gates.items()},'ranking':ranking,'frozen':frozen}
    selected=record(study,'C-failure-guard-device-CV',config,selection);write_json(study/'frozen_recipes.json',selected['frozen']);confirmations={}
    for n in selected['frozen']:
        def confirm(folder,rec,n=n):
            mask=folds==3;fit,held=subset(tr,~mask),subset(tr,mask);base=controls('C',official,fit);base.save(folder/'parent.npz')
            control,_,_=build(base,fit,dict(trees=240,min_leaf=100));m,info=fit_failure_guard(base,fit.x,fit.y,tg[~mask],**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=enable_failure_guard(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(held.x),restored.predict(held.x))
            ref=measured('C',control,held,tg[mask],ts[mask]);v=measured('C',m,held,tg[mask],ts[mask]);g=checks('C',ref,v);rec.log(0,scalar_points(ref,'reference'));rec.log(1,scalar_points(v,'candidate'))
            print('CONFIRM',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'held_engines':sorted(set(tg[mask]))}
        confirmations[n]=record(study,'C-'+n+'-engine-confirmation',{**config,'frozen':n},confirm)
    for n in selected['frozen']:
        def public(folder,rec,n=n):
            deployed=load_model(ROOT/cfg['selected_checkpoints']['C']);ref=measured('C',deployed,va,vg,vs);m,info=fit_failure_guard(deployed,tr.x,tr.y,tg,**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=enable_failure_guard(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));v=measured('C',m,va,vg,vs);g=checks('C',ref,v)
            g['checks']['training_CV']=selected['gates'][n];g['checks']['separate_engine_confirmation']=confirmations[n]['gate']['pass'];g['pass']=all(g['checks'].values())
            rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'C-'+n+'-fixed-public',{**config,'frozen':n},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
