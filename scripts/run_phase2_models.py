"""Frozen train-side selection followed by paired stage-floor public validation."""
from __future__ import annotations
import argparse
import copy
from datetime import UTC,datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BASELINE_CPU_THREADS'): os.environ[key]='1'
import numpy as np
from zhixun.a_gas_runtime import fit_gas_head,enable_gas_head
from zhixun.b_round_model import continue_b
from zhixun.c_boost_runtime import fit_bounded_boost,enable_bounded_boost
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.c_round_model import continue_c
from zhixun.data import Dataset,digest,load_dataset,verify_inputs,verify_split,write_json
from zhixun.vendor.model import Model
from zhixun.metrics import classification_metrics
from zhixun.b_round_model import measure_b
from zhixun.c_model import c_metrics
from zhixun.phase2_models import fit_gas_kernel,fit_stage_tree,enable_stage_head
from run_takeover_study import CURRENT,evaluate,gate,metadata,scalar_points,record

A_RECIPES={
 'shape-rbf-low':dict(transform='shape',gamma=.2,ridge=.001,share=1.),
 'shape-rbf':dict(transform='shape',gamma=1.,ridge=.001,share=1.),
 'shape-rbf-regularized':dict(transform='shape',gamma=1.,ridge=.01,share=1.),
 'shape-rbf-local':dict(transform='shape',gamma=3.,ridge=.001,share=1.),
 'asinh-rbf':dict(transform='asinh',gamma=.5,ridge=.001,share=1.),
 'asinh-rbf-regularized':dict(transform='asinh',gamma=1.,ridge=.01,share=1.),
 'hybrid-rbf':dict(transform='hybrid',gamma=.5,ridge=.001,share=1.),
 'shape-rbf-mix':dict(transform='shape',gamma=1.,ridge=.001,share=.85),
}
B_RECIPES={
 'nonlinear-l2':dict(objective='regression',trees=160,step=.65,near_multiplier=1.,min_leaf=80),
 'nonlinear-quantile':dict(objective='quantile',trees=160,step=.65,near_multiplier=2.,min_leaf=100),
 'nonlinear-near':dict(objective='regression',trees=200,step=.85,near_multiplier=3.,min_leaf=120),
}
C_RECIPES={f'{objective}-{cap}':dict(objective=objective,trees=160,up_cap=up,down_cap=down,soft_scale=tau,
                                    leaves=31,min_leaf=180)
           for objective in ('regression','quantile','soft_asymmetric')
           for cap,up,down,tau in (('balanced',24.,24.,45.),('safer',18.,45.,55.),('wide',36.,45.,70.))}


def load_model(path): return enable_stage_head(enable_bounded_boost(enable_gas_head(Model.load(path))))
def subset(data,mask): return Dataset(tuple(np.asarray(data.ids)[mask]),data.x[mask],data.y[mask],frozenset())
def rows(task,split): return [json.loads(s) for s in (ROOT/f'data/{task}/{split}.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]


def stages(task,raw):
    if task=='A':
        order=np.array([r['meta']['source_index'] for r in raw]); cuts=np.quantile(order,[.25,.5,.75])
        return np.array(['source-order-'+str(int(i)) for i in np.searchsorted(cuts,order,side='right')])
    if task=='B': return np.array([r['meta']['bearing'] for r in raw])
    return np.array([r['meta']['source_subset'] for r in raw])


def measured(task,model,data,groups,stage):
    stats=evaluate(task,model,data,groups)
    by={}
    for g in np.unique(stage):
        mask=stage==g
        by[g]=evaluate(task,model,subset(data,mask),groups[mask])['overall']
    stats['stages']=by
    main='macro_f1' if task=='A' else 'rmse'
    values=[r[main] for r in by.values()]
    stats['stage_summary']={'count':len(by),'worst_main':min(values) if task=='A' else max(values),
                             'equal_weight_mean_main':float(np.mean(values))}
    return stats


def stage_gate(task,before,after):
    result=gate(task,before,after)
    main='macro_f1' if task=='A' else 'rmse'
    a,b=before['stage_summary']['worst_main'],after['stage_summary']['worst_main']
    result['checks']['worst_stage_not_worse']=b>=a-1e-10 if task=='A' else b<=a+1e-9
    if task!='A':
        relative=[1-after['stages'][g][main]/before['stages'][g][main] for g in before['stages']]
        result['checks']['no_stage_rmse_regression_over_half_percent']=min(relative)>=-.005
        result['minimum_stage_relative_gain']=min(relative)
        result['mean_stage_relative_gain']=float(np.mean(relative))
    else:
        result['checks']['toluene_precision_not_worse']=after['classes']['Toluene']['precision']>=before['classes']['Toluene']['precision']
    result['pass']=all(result['checks'].values())
    return result


def build(task,parent,data,recipe):
    if task=='A': return fit_gas_kernel(parent,data.x,data.y,**recipe)
    return fit_stage_tree(parent,data.x,data.y,**recipe)


def cold_parent(task,official,data):
    m=Model(official.meta['task'],official.meta['paths'],official.meta['classes'],data.x,data.y,
            hidden=official.meta['hidden'],seed=42,learning_rate=.003,batch_size=128)
    m.meta['profile']=task
    m.fit(data.x,data.y,20 if task=='A' else 15)
    if task=='A': return fit_gas_head(m,data.x,data.y)[0]
    if task=='B': return continue_b(m,data.x,data.y)[0]
    m=continue_c(m,data.x,data.y,epochs=2,learning_rate=.0003,strategy='condition')[0]
    m=fit_bounded_boost(m,data.x,data.y,deadline=math.inf)[0]
    risk_calibrate(m,data.x,data.y,time.monotonic()+120)
    return m


def rank_score(task,before,after):
    if task=='A': return .6*after['overall']['macro_f1']+.4*after['stage_summary']['worst_main']
    a,b=before['overall'],after['overall']
    score=.5*b['rmse']/a['rmse']+.25*b['mae']/a['mae']+.25*after['stage_summary']['worst_main']/before['stage_summary']['worst_main']
    if task=='C': score+=.1*np.log1p(b['nasa_reference_sum']/a['nasa_reference_sum'])
    return -score


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('task',choices=list('ABC'));args=ap.parse_args();task=args.task
    spec=verify_inputs(task,ROOT);official=load_model(ROOT/f'data/{task}/checkpoint.npz')
    selected=json.loads((ROOT/'configs/enterprise_takeover_20261125.json').read_text(encoding='utf-8'))
    current=load_model(ROOT/selected['selected_checkpoints'][task]);nov24=load_model(ROOT/'artifacts'/CURRENT[task])
    training,validation=[load_dataset(ROOT/f'data/{task}/{s}.jsonl',official,task) for s in ('train','validation')]
    verify_split(training,validation)
    raw_train,raw_val=rows(task,'train'),rows(task,'validation')
    tg,vg=metadata(task,'train'),metadata(task,'validation');ts,vs=stages(task,raw_train),stages(task,raw_val)
    recipes={'A':A_RECIPES,'B':B_RECIPES,'C':C_RECIPES}[task]
    out=ROOT/'artifacts'/f'{task.lower()}-study-stage-floor-{datetime.now(UTC):%Y%m%dT%H%M%S}'
    out.mkdir()
    commit=subprocess.check_output(['git','--git-dir',str(ROOT/'.git'),'--work-tree',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    config={'task':task,'seed':42,'code_commit':commit,'source_sha256':digest(Path(__file__)),
            'model_source_sha256':digest(ROOT/'src/zhixun/phase2_models.py'),'official_data':spec,
            'comparison':'official-start vs evaluated-20261124 vs selected-20261126 vs new train-CV-selected candidates',
            'scope':'fixed_authorized_public_plus_separate_training_holdout',
            'scoring_formula_status':'not_supplied_no_official_score_prediction',
            'platform_feedback':{'version':'evaluated_20261124','objective_total':15.244628,'maximum':35,
                                 'mean_performance':6.203344,'worst_stage':.311125,'recovery':3.730159,
                                 'stability':5.,'resource_efficiency':0.,'resource_score_not_yet_computed':True},
            'public_stage_proxy':{'A':'four_source_order_blocks_not_official_time','B':'held_public_bearings','C':'public_source_subsets'}[task],
            'adoption_conditions':'overall gate AND worst stage nonregression AND train-side CV gate; regression no stage >0.5% RMSE regression',
            'sampler_control':selected['sampler_checkpoint_path'],'sampler_retraining':False,
            'current_sha256':digest(ROOT/selected['selected_checkpoints'][task]),'recipes':recipes,
            'selection':'rank on training-side holdout only; at most top two recipes see public validation; no public refitting',
            'new_annotation_rows':0}
    write_json(out/'registration.json',config);print('STUDY',out,flush=True)
    def baseline(folder,rec):
        result={}
        for i,(role,model) in enumerate((('official',official),('evaluated_20261124',nov24),('selected_20261126',current))):
            result[role]=measured(task,model,validation,vg,vs);rec.log(i,scalar_points(result[role],role))
        print('BASELINE',task,{r:v['overall'] for r,v in result.items()},flush=True)
        return {'metrics':result}
    baseline_record=record(out,f'{task}-stage-baselines',config,baseline)
    reference=baseline_record['metrics']['selected_20261126']
    def cross_validate(folder,rec):
        if task=='A':
            fold_id=np.zeros(len(training.y),dtype=int)
            order=np.array([r['meta']['source_index'] for r in raw_train])
            for label in range(6):
                local=np.flatnonzero(training.y==label);local=local[np.argsort(order[local])]
                for i,block in enumerate(np.array_split(local,3)): fold_id[block]=i
            folds=[fold_id==i for i in range(3)]
        elif task=='B': folds=[tg==g for g in np.unique(tg)]
        else:
            engine=np.array([f"{r['meta']['source_subset']}/{r['meta']['unit']}" for r in raw_train])
            held=set()
            for g in np.unique(ts):
                keys=sorted(set(engine[ts==g]),key=lambda v:hashlib.sha256(('stage-floor-42/'+v).encode()).digest())
                held.update(keys[:max(1,len(keys)//5)])
            folds=[np.isin(engine,list(held))]
        results={k:[] for k in ('reference',*recipes)}
        oof={k:np.zeros((len(training.y),6)) if task=='A' else np.zeros(len(training.y)) for k in results}
        observed=np.zeros(len(training.y),dtype=bool);partitions=[]
        for i,mask in enumerate(folds):
            fit=subset(training,~mask);held=subset(training,mask);observed|=mask
            base=cold_parent(task,official,fit)
            stats=measured(task,base,held,tg[mask],ts[mask]);results['reference'].append(stats);oof['reference'][mask]=base.predict(held.x)
            partition={'fold':i,'fit_rows':len(fit.y),'held_rows':len(held.y),'held_groups':sorted(set(tg[mask])),'fit_groups':sorted(set(tg[~mask])),
                       'parent_fitted_only_on_fit_rows':True,'recipes':{}}
            for name,recipe in recipes.items():
                candidate,audit=build(task,base,fit,recipe);p=candidate.predict(held.x);oof[name][mask]=p
                stats=measured(task,candidate,held,tg[mask],ts[mask]);results[name].append(stats)
                partition['recipes'][name]={'metrics':stats,'fit':audit}
                rec.log(i,scalar_points(stats,f'{name}/fold_{i}'))
            partitions.append(partition);write_json(folder/'fold_progress.json',partitions)
            print('CV_FOLD',task,i+1,len(folds),flush=True)
        # Evaluate stored predictions using exactly the same metric routines.
        class Prediction:
            def __init__(self,p):self.p=p;self.meta=official.meta
            def predict(self,x):return self.p
        data=subset(training,observed);aggregate={}
        for name,p in oof.items():
            predicted=p[observed]
            stats=evaluate(task,Prediction(predicted),data,tg[observed])
            phase={}
            for g in np.unique(ts[observed]):
                mask=ts[observed]==g
                if task=='A': phase[g]=classification_metrics(predicted[mask],data.y[mask],official.meta['classes'])[0]
                elif task=='B': phase[g]=measure_b(predicted[mask],data.y[mask])['overall']
                else: phase[g]=c_metrics(predicted[mask],data.y[mask])
            values=[r['macro_f1' if task=='A' else 'rmse'] for r in phase.values()]
            stats.update(stages=phase,stage_summary={'count':len(phase),'worst_main':min(values) if task=='A' else max(values),
                                                  'equal_weight_mean_main':float(np.mean(values))})
            aggregate[name]=stats
        gates={name:stage_gate(task,aggregate['reference'],aggregate[name]) for name in recipes}
        ranked=sorted(recipes,key=lambda n:(gates[n]['pass'],rank_score(task,aggregate['reference'],aggregate[n])),reverse=True)
        rec.log(99,scalar_points(aggregate,'aggregate_holdout'))
        np.savez_compressed(folder/'oof_predictions.npz',y=data.y,**{k:v[observed] for k,v in oof.items()})
        print('CV_RANKING',task,[(n,gates[n]['pass'],round(rank_score(task,aggregate['reference'],aggregate[n]),6)) for n in ranked],flush=True)
        return {'scope':'training_only_cold_parent_holdout','metrics':aggregate,'gates':gates,'ranking':ranked,'partitions':partitions}
    cv=record(out,f'{task}-train-selection',{**config,'scope':'training_only_cold_parent_holdout'},cross_validate)
    write_json(out/'frozen_public_recipes.json',cv['ranking'][:2])
    for name in cv['ranking'][:2]:
        def candidate(folder,rec,name=name):
            model,fit=build(task,current,training,recipes[name]);model.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz')
            np.testing.assert_array_equal(model.predict(validation.x),restored.predict(validation.x))
            stats=measured(task,restored,validation,vg,vs);decision=stage_gate(task,reference,stats)
            decision['train_holdout_gate']=cv['gates'][name]['pass'];decision['pass'] &=decision['train_holdout_gate']
            rec.log(0,scalar_points(reference,'parent'));rec.log(1,{**scalar_points(stats,'candidate'),'decision/adopted':int(decision['pass'])})
            print('PUBLIC_CANDIDATE',task,name,stats['overall'],decision,flush=True)
            return {'parent':reference,'candidate':stats,'fit':fit,'adoption':decision,'selected':'candidate' if decision['pass'] else 'parent',
                    'checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(out,f'{task}-{name}',{**config,'recipe':name,'parameters':recipes[name]},candidate)

if __name__=='__main__':main()
