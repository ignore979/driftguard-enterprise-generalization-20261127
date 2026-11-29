"""OOF constrained condition weights; separate engine-fold2 confirmation; fixed public."""
from pathlib import Path
from datetime import UTC,datetime
import sys,os,json,hashlib,subprocess,time,itertools
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_generalization_study import controls,checks
from run_takeover_study import record,metadata,scalar_points
from run_stage_calibration import aggregate
from run_c_efficient_recovery import build
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
from zhixun.contest_next_runtime import load_model
from zhixun.c_risk_readout import fit_risk_readout
from zhixun.c_condition_mix import attach_condition_mix,enable_condition_mix
from zhixun.c_round_model import OPERATING_SETTING
CHOICES=(0.,.25,.5,1.)
def main():
    official=load_model(ROOT/'data/C/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',official,'C') for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata('C','train'),metadata('C','validation');ts,vs=stages('C',rows('C','train')),stages('C',rows('C','validation'));assign={}
    for source in np.unique(ts):
        keys=sorted(set(tg[ts==source]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
        for i,k in enumerate(keys):assign[k]=i%5
    folds=np.array([assign[k] for k in tg]);cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));parents=ROOT/'artifacts/c-study-generalization-20261126T140131/C-train-CV'
    study=ROOT/'artifacts'/f'c-study-condition-mixture-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/c_condition_mix.py'),'data':verify_inputs('C',ROOT),'sampler_control':cfg['sampler_checkpoint_path'],
      'comparison':'confirmed 240-tree head versus condition-wise mixture of confirmed and deployed-half-share MSE head with identical native tensors/scalers/Adam',
      'selection':'learn six discrete weights on engine OOF folds0/1; exact additive risk search then full gates including P95; freeze top2; independent engine fold2 confirmation then unchanged public',
      'choices':CHOICES,'adoption_conditions':'all selection folds, separate confirmation and public: strict RMSE improvement; MAE,NASA,near<50 RMSE/P95,worst condition/source,long-life nonregression; per source RMS regression <=0.5%',
      'scope':'training-side OOF used to FIT mixture weights; OOF scores are development selection, not unbiased generalization; fold2 confirmation disjoint from fitting engines of its shadow models',
      'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'unrecognized_condition_fallback':'confirmed_parent'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def selection(folder,rec):
        panels=[];regimes=np.array([0,10,20,25,35,42]);source_names=np.unique(ts);tables=[];conditions=[];limits=[]
        for i in (0,1):
            mask=folds==i;fit,held=subset(tr,~mask),subset(tr,mask);base=load_model(parents/f'fold_{i}_parent.npz');old,_,_=build(base,fit,dict(trees=240,min_leaf=100));new,info=fit_risk_readout(base,fit.x,fit.y,tg[~mask],asymmetry=0.,balanced=False)
            a,b=old.predict(held.x),new.predict(held.x);regime=np.rint(held.x[:,official.meta['paths'].index(OPERATING_SETTING)]).astype(int);ref=aggregate('C',a,held,tg[mask],ts[mask],official)
            panel={'fold':i,'data':held,'groups':tg[mask],'stages':ts[mask],'old':a,'new':b,'regime':regime,'reference':ref};panels.append(panel)
            table=np.zeros((6,4,5+len(source_names)));cond=np.zeros((6,4));sources=ts[mask]
            def vector(pred,local):
                err=pred-held.y[local];y=held.y[local];src=sources[local];sq=err**2
                return np.array([sq.sum(),abs(err).sum(),np.expm1(np.where(err>0,err/10,-err/13)).sum(),sq[y<50].sum(),sq[y>=200].sum(),*[sq[src==s].sum() for s in source_names]])
            for j,r in enumerate(regimes):
                local=regime==r
                for k,alpha in enumerate(CHOICES):
                    p=a[local]+alpha*(b[local]-a[local]);table[j,k]=vector(p,local);cond[j,k]=table[j,k,0]/max(int(local.sum()),1)
            basevec=table[:,0].sum(axis=0);lim=basevec.copy();worst=max(ref['stages'][s]['overall']['rmse'] if 'overall' in ref['stages'][s] else ref['stages'][s]['rmse'] for s in ref['stages']) if 'stages' in ref else ref['stage_summary']['worst_main']
            for j,s in enumerate(source_names):lim[5+j]=min(basevec[5+j]*1.005**2,worst**2*int(np.sum(sources==s)))
            tables.append(table);conditions.append(cond);limits.append(lim)
            np.savez_compressed(folder/f'fold{i}_predictions.npz',y=held.y,old=a,new=b,regime=regime,groups=tg[mask],sources=sources)
            rec.log(i,scalar_points(ref,f'fold{i}/reference'));print('OOF_READY',i,flush=True)
        combos=np.array(list(itertools.product(range(4),repeat=6)),int);scores=[];violations=[];feasible=[]
        for combo in combos:
            score=0.;violated=0
            for p,table,cond,limit in zip(panels,tables,conditions,limits,strict=True):
                v=table[np.arange(6),combo].sum(axis=0);scale=np.maximum(abs(limit),1.)
                violated+=int(np.sum(v>limit+1e-10*scale));violated+=int(np.any(cond[np.arange(6),combo]>max(cond[:,0])+1e-9))
                violated+=int(v[0]>=table[:,0,0].sum()-1e-6);score+=v[0]/table[:,0,0].sum()
            scores.append(score);violations.append(violated)
        rank=sorted(range(len(combos)),key=lambda j:(violations[j],scores[j]));tried=[]
        for index in rank[:160]:
            weights={str(r):CHOICES[int(k)] for r,k in zip(regimes,combos[index],strict=True)};gates=[];stats=[]
            for p in panels:
                w=np.array([weights[str(r)] for r in p['regime']]);v=aggregate('C',p['old']+w*(p['new']-p['old']),p['data'],p['groups'],p['stages'],official);g=checks('C',p['reference'],v);gates.append(g);stats.append(v)
            tried.append({'weights':weights,'gates':gates,'metrics':stats,'pass':all(g['pass'] for g in gates),'score':scores[index],'precheck_violations':violations[index]})
            if len([r for r in tried if r['pass']])>=2:break
        tried.sort(key=lambda r:(not r['pass'],r['precheck_violations'],r['score']));frozen=tried[:2]
        write_json(folder/'frozen_before_confirmation.json',frozen);np.savez_compressed(folder/'risk_search.npz',combinations=combos,scores=scores,violations=violations)
        for j,row in enumerate(frozen):
            rec.log(10+j,{'mixture/selection_pass':int(row['pass']),'mixture/score':row['score'],**{'weight/'+k:v for k,v in row['weights'].items()}});print('FROZEN',row['weights'],'PASS',row['pass'],flush=True)
        return {'frozen':frozen,'search_combinations':len(combos),'exact_full_gate_evaluations':len(tried),'feasible_prechecks':sum(v==0 for v in violations),'readout_models_trained':4,'native_parents_reused':2,'selection_scores_are_optimistic':True}
    selected=record(study,'C-condition-OOF-weight-selection',config,selection);write_json(study/'frozen_recipes.json',selected['frozen']);confirmations=[]
    for j,row in enumerate(selected['frozen']):
        def confirmation(folder,rec,row=row):
            mask=folds==2;fit,held=subset(tr,~mask),subset(tr,mask);assert not set(tg[mask])&set(tg[~mask]);base=controls('C',official,fit);base.save(folder/'parent.npz');old,_,_=build(base,fit,dict(trees=240,min_leaf=100));new,_=fit_risk_readout(base,fit.x,fit.y,tg[~mask],asymmetry=0.,balanced=False);model=attach_condition_mix(old,new,row['weights']);model.save(folder/'checkpoint.npz');restored=enable_condition_mix(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(model.predict(held.x),restored.predict(held.x))
            a=measured('C',old,held,tg[mask],ts[mask]);b=measured('C',model,held,tg[mask],ts[mask]);g=checks('C',a,b);rec.log(0,scalar_points(a,'reference'));rec.log(1,scalar_points(b,'candidate'));print('CONFIRM',row['weights'],b['overall'],'PASS',g,flush=True)
            return {'reference':a,'candidate':b,'gate':g,'weights':row['weights'],'held_engines':sorted(set(tg[mask])),'fit_engines':sorted(set(tg[~mask]))}
        confirmations.append(record(study,f'C-mixture{j}-engine-fold2-confirmation',{**config,'frozen_weights':row['weights']},confirmation))
    for j,row in enumerate(selected['frozen']):
        def public(folder,rec,row=row,j=j):
            old=load_model(ROOT/cfg['selected_checkpoints']['C']);new,_=fit_risk_readout(old,tr.x,tr.y,tg,asymmetry=0.,balanced=False);model=attach_condition_mix(old,new,row['weights']);model.save(folder/'checkpoint.npz');restored=enable_condition_mix(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x))
            a=measured('C',old,va,vg,vs);b=measured('C',restored,va,vg,vs);g=checks('C',a,b);g['checks']['training_OOF']=row['pass'];g['checks']['independent_engine_fold2']=confirmations[j]['gate']['pass'];g['pass']=all(g['checks'].values());rec.log(0,scalar_points(a,'reference'));rec.log(1,{**scalar_points(b,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',row['weights'],b['overall'],'PASS',g,flush=True)
            return {'reference':a,'candidate':b,'gate':g,'weights':row['weights'],'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,f'C-mixture{j}-fixed-public',{**config,'frozen_weights':row['weights']},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
