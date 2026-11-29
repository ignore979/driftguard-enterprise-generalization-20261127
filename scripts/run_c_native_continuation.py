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
from zhixun.c_native_continuation import fit_native_continuation
RECIPES={
 'balanced2-lr1e4':dict(epochs=2,rate=.0001,near_weight=2.,tail_weight=.2,balanced=True),
 'balanced5-lr1e4':dict(epochs=5,rate=.0001,near_weight=2.,tail_weight=.2,balanced=True),
 'balanced5-lr3e4':dict(epochs=5,rate=.0003,near_weight=2.,tail_weight=.2,balanced=True),
 'balanced10-lr1e4':dict(epochs=10,rate=.0001,near_weight=2.,tail_weight=.2,balanced=True),
 'rows5-symmetric':dict(epochs=5,rate=.0001,near_weight=1.,tail_weight=0.,balanced=False)}
def main():
    official=load_model(ROOT/'data/C/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',official,'C') for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata('C','train'),metadata('C','validation');ts,vs=stages('C',rows('C','train')),stages('C',rows('C','validation'));assign={}
    for source in np.unique(ts):
        keys=sorted(set(tg[ts==source]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
        for i,k in enumerate(keys):assign[k]=i%5
    folds=np.array([assign[k] for k in tg]);cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));parents=ROOT/'artifacts/c-study-generalization-20261126T140131/C-train-CV'
    study=ROOT/'artifacts'/f'c-study-native-continuation-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/c_native_continuation.py'),'data':verify_inputs('C',ROOT),'recipes':RECIPES,'sampler_control':cfg['sampler_checkpoint_path'],
      'comparison':'same-parent production-style 240-tree readout control versus continued native128 Adam and newly fit bounded/risk/readout heads',
      'selection':'cached train-only engine folds0/1; freeze two; fit new parent on source-stratified engine fold3; unchanged fixed public; development folds have been used previously',
      'adoption_conditions':'strict main RMSE improvement; MAE,NASA,near<50 RMSE/P95,worst condition/source and long-life RMSE nonregression in each selection fold, confirmation and public',
      'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'capacity_limit':128,'optimizer_reset':False}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def selection(folder,rec):
        evidence=[];scores={n:[] for n in RECIPES};gates={n:[] for n in RECIPES}
        for i in (0,1):
            mask=folds==i;fit,held=subset(tr,~mask),subset(tr,mask);assert not set(tg[mask])&set(tg[~mask]);p=parents/f'fold_{i}_parent.npz';base=load_model(p)
            control,_,cpu=build(base,fit,dict(trees=240,min_leaf=100));ref=measured('C',control,held,tg[mask],ts[mask]);candidates={};rec.log(i,scalar_points(ref,f'fold{i}/reference'))
            for n,r in RECIPES.items():
                start=time.process_time();m,info=fit_native_continuation(base,fit.x,fit.y,tg[~mask],**r);cost=time.process_time()-start
                v=measured('C',m,held,tg[mask],ts[mask]);g=checks('C',ref,v);scores[n].append(v['overall']['rmse']/ref['overall']['rmse']+.1*np.log1p(v['overall']['nasa_reference_sum']/ref['overall']['nasa_reference_sum']));gates[n].append(g['pass'])
                candidates[n]={'metrics':v,'gate':g,'fit':info,'cpu_seconds':cost};rec.log(i,{**scalar_points(v,f'fold{i}/{n}'),f'fold{i}/{n}/cpu_seconds':cost})
                print('CV',i,n,'RMSE',v['overall']['rmse'],'NASA',v['overall']['nasa_reference_sum'],'PASS',g['pass'],flush=True)
            evidence.append({'fold':i,'parent_sha256':digest(p),'reference':ref,'reference_fit_cpu':cpu,'candidates':candidates,'held_engines':sorted(set(tg[mask]))});write_json(folder/'progress.json',evidence)
        ranking=sorted(RECIPES,key=lambda n:(not all(gates[n]),np.mean(scores[n])));frozen=ranking[:2];write_json(folder/'frozen_before_confirmation.json',frozen)
        return {'folds':evidence,'gates':{n:all(v) for n,v in gates.items()},'ranking':ranking,'frozen':frozen}
    selected=record(study,'C-native-device-CV',config,selection);write_json(study/'frozen_recipes.json',selected['frozen']);confirmations={}
    for n in selected['frozen']:
        def confirm(folder,rec,n=n):
            mask=folds==3;fit,held=subset(tr,~mask),subset(tr,mask);base=controls('C',official,fit);base.save(folder/'parent.npz')
            control,_,_=build(base,fit,dict(trees=240,min_leaf=100));m,info=fit_native_continuation(base,fit.x,fit.y,tg[~mask],**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz');np.testing.assert_array_equal(m.predict(held.x),restored.predict(held.x))
            ref=measured('C',control,held,tg[mask],ts[mask]);v=measured('C',m,held,tg[mask],ts[mask]);g=checks('C',ref,v);rec.log(0,scalar_points(ref,'reference'));rec.log(1,scalar_points(v,'candidate'))
            print('CONFIRM',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'held_engines':sorted(set(tg[mask]))}
        confirmations[n]=record(study,'C-'+n+'-engine-confirmation',{**config,'frozen':n},confirm)
    for n in selected['frozen']:
        def public(folder,rec,n=n):
            deployed=load_model(ROOT/cfg['selected_checkpoints']['C']);ref=measured('C',deployed,va,vg,vs);m,info=fit_native_continuation(deployed,tr.x,tr.y,tg,**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz');np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));v=measured('C',m,va,vg,vs);g=checks('C',ref,v)
            g['checks']['training_CV']=selected['gates'][n];g['checks']['separate_engine_confirmation']=confirmations[n]['gate']['pass'];g['pass']=all(g['checks'].values())
            rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'C-'+n+'-fixed-public',{**config,'frozen':n},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
