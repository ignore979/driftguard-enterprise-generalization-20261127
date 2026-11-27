"""Preregister substantial CPU readouts, engine/device holdout, then frozen public checks."""
from __future__ import annotations
import argparse
from datetime import UTC,datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
from run_phase2_models import rows,stages,measured,stage_gate,cold_parent,subset
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.generalization_readout import fit_readout,enable_readout
from zhixun.stage_calibration import fit_bearing_safety
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
import numpy as np

def recipes(task):
    if task=='C':return {
        'raw-residual-l2':dict(feature_mode='raw',target='residual'),
        'condition-residual-l2':dict(feature_mode='condition',target='residual'),
        'condition-direct-l2':dict(feature_mode='condition',target='direct'),
        'condition-residual-l1':dict(feature_mode='condition',target='residual',objective='regression_l1'),
        'condition-risk-l2':dict(feature_mode='condition',target='residual',near_weight=2.,long_weight=1.5),
        'condition-guarded-l2':dict(feature_mode='condition',target='residual',guard_near=True),
        'condition-half-l2':dict(feature_mode='condition',target='residual',share=.5),
        'condition-direct-quantile':dict(feature_mode='condition',target='direct',objective='quantile'),
    }
    return {
        'robust-residual-l2':dict(feature_mode='robust',target='residual',min_leaf=60),
        'robust-direct-l2':dict(feature_mode='robust',target='direct',min_leaf=60),
        'robust-residual-l1':dict(feature_mode='robust',target='residual',objective='regression_l1',min_leaf=60),
        'robust-half-l2':dict(feature_mode='robust',target='residual',share=.5,min_leaf=100),
        'robust-device-balanced':dict(feature_mode='robust',target='residual',min_leaf=80,balanced_groups=True),
        'robust-device-risk':dict(feature_mode='robust',target='residual',min_leaf=80,balanced_groups=True,near_weight=2.),
        'robust-guarded-l2':dict(feature_mode='robust',target='residual',min_leaf=80,guard_near=True),
        'robust-direct-quantile':dict(feature_mode='robust',target='direct',objective='quantile',min_leaf=80),
    }

def controls(task,official,fit):
    model=cold_parent(task,official,fit)
    if task=='B':model=fit_bearing_safety(model,fit.x,fit.y,threshold=.75,strength=.75)[0]
    return model

def checks(task,before,after):
    d=stage_gate(task,before,after)
    if task=='C':
        d['checks']['long_life_rmse_not_worse']=after['lifetime']['200-10000']['rmse']<=before['lifetime']['200-10000']['rmse']
        d['checks']['worst_condition_not_worse']=max(v['rmse'] for v in after['conditions'].values())<=max(v['rmse'] for v in before['conditions'].values())
    else:
        old=before['device']['rul_ranges_minutes'].get('1000-inf')
        if old is not None:
            d['checks']['long_life_rmse_not_worse']=after['device']['rul_ranges_minutes']['1000-inf']['rmse']<=old['rmse']
    d['pass']=all(d['checks'].values());return d

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('task',choices=('B','C'));args=ap.parse_args();task=args.task
    spec=verify_inputs(task,ROOT);official=load_model(ROOT/f'data/{task}/checkpoint.npz')
    selected=json.loads((ROOT/'configs/enterprise_stage_floor_20261126.json').read_text(encoding='utf-8'))
    parent_file=ROOT/selected['selected_checkpoints'][task];parent=load_model(parent_file)
    tr,va=[load_dataset(ROOT/f'data/{task}/{s}.jsonl',official,task) for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata(task,'train'),metadata(task,'validation');ts,vs=stages(task,rows(task,'train')),stages(task,rows(task,'validation'))
    raw=rows(task,'train');recipe=recipes(task)
    study=ROOT/'artifacts'/f'{task.lower()}-study-generalization-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':task,'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/generalization_readout.py'),
            'data':spec,'scope':'train_only_device_holdout_then_frozen_authorized_public',
            'comparison':'phase2 confirmed industrial parent vs nonlinear residual/direct readouts preserving native parent',
            'parent_checkpoint_sha256':digest(parent_file),'recipes':recipe,'new_annotation_rows':0,
            'selection':'rank only by train held evidence, freeze at most two for public; no public fitting',
            'adoption_conditions':'train holdout and public RMSE/MAE, worst stage, NASA C, near-failure RMSE/P95 and long-life RMSE all nonregression; require main improvement',
            'sampler_control':selected['sampler_checkpoint_path'],'new_sampler_used_for_this_comparison':False,
            'model_budget':'single CPU booster <=320 trees, <=4MiB decompressed, original MLP/scalers/Adam preserved'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    reference=measured(task,parent,va,vg,vs)
    def cv(folder,rec):
        if task=='B':folds=[tg==g for g in np.unique(tg)]
        else:
            # Two non-overlapping engine sets, both source-stratified; distinct from public devices.
            engine=np.array([f"{r['meta']['source_subset']}/{r['meta']['unit']}" for r in raw]);assign={}
            for source in np.unique(ts):
                keys=sorted(set(engine[ts==source]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
                for i,key in enumerate(keys):assign[key]=i%5
            group=np.array([assign[k] for k in engine]);folds=[group==i for i in (0,1)]
        evidence=[];pred={n:np.zeros(len(tr.y)) for n in ('reference',*recipe)};seen=np.zeros(len(tr.y),bool)
        for i,mask in enumerate(folds):
            fit,held=subset(tr,~mask),subset(tr,mask);seen|=mask
            base=controls(task,official,fit);base.save(folder/f'fold_{i}_parent.npz')
            pred['reference'][mask]=base.predict(held.x)
            ref=measured(task,base,held,tg[mask],ts[mask]);arms={}
            rec.log(i,scalar_points(ref,f'fold_{i}/reference'))
            for name,settings in recipe.items():
                model,fit_audit=fit_readout(base,fit.x,fit.y,groups=tg[~mask],**settings)
                pred[name][mask]=model.predict(held.x)
                stat=measured(task,model,held,tg[mask],ts[mask]);gate=checks(task,ref,stat)
                arms[name]={'metrics':stat,'gate':gate,'fit':fit_audit}
                rec.log(i,scalar_points(stat,f'fold_{i}/{name}'))
                print('CV',task,i,name,round(stat['overall']['rmse'],4),'NASA',stat['overall'].get('nasa_reference_sum'),'pass',gate['pass'],flush=True)
            evidence.append({'fold':i,'fit_rows':len(fit.y),'held_rows':len(held.y),'fit_groups':sorted(set(tg[~mask])),
                             'held_groups':sorted(set(tg[mask])),'reference':ref,'recipes':arms})
            write_json(folder/'fold_progress.json',evidence)
        # Reuse exact metric functions with saved out-of-fold predictions.
        from run_stage_calibration import aggregate
        data=subset(tr,seen);metrics={}
        class Prediction:
            meta=official.meta
            def __init__(self,p):self.p=p
            def predict(self,x):return self.p
        for name,p in pred.items():
            if task=='B':metrics[name]=aggregate(task,p[seen],data,tg[seen],ts[seen],official)
            else:
                from run_takeover_study import evaluate
                from zhixun.c_model import c_metrics
                stat=evaluate(task,Prediction(p[seen]),data,tg[seen]);stage={}
                for g in np.unique(ts[seen]):
                    mask=ts[seen]==g;stage[g]=c_metrics(p[seen][mask],data.y[mask])
                stat.update(stages=stage,stage_summary={'count':len(stage),'worst_main':max(v['rmse'] for v in stage.values()),
                              'equal_weight_mean_main':float(np.mean([v['rmse'] for v in stage.values()]))});metrics[name]=stat
        gates={name:checks(task,metrics['reference'],m) for name,m in metrics.items() if name!='reference'}
        def score(name):
            a,b=metrics['reference'],metrics[name]
            value=.5*b['overall']['rmse']/a['overall']['rmse']+.3*b['stage_summary']['worst_main']/a['stage_summary']['worst_main']
            if task=='C':value+=.2*np.log1p(b['overall']['nasa_reference_sum']/a['overall']['nasa_reference_sum'])
            else:value+=.2*b['near_failure']['rmse']/a['near_failure']['rmse']
            return -value
        ranking=sorted(recipe,key=lambda n:(gates[n]['pass'],score(n)),reverse=True)
        rec.log(99,scalar_points(metrics,'aggregate_holdout'))
        np.savez_compressed(folder/'oof_predictions.npz',y=data.y,**{k:v[seen] for k,v in pred.items()})
        print('RANK',task,[(n,gates[n]['pass']) for n in ranking],flush=True)
        return {'scope':'cold_parent_training_device_holdout','metrics':metrics,'gates':gates,'ranking':ranking,'folds':evidence}
    cv_result=record(study,task+'-train-CV',config,cv);frozen=cv_result['ranking'][:2]
    write_json(study/'frozen_public_recipes.json',frozen)
    for name in frozen:
        def public(folder,rec,name=name):
            model,fit=fit_readout(parent,tr.x,tr.y,groups=tg,**recipe[name]);model.save(folder/'checkpoint.npz')
            restored=enable_readout(load_model(folder/'checkpoint.npz'))
            np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x))
            stat=measured(task,restored,va,vg,vs);gate=checks(task,reference,stat)
            gate['training_holdout_pass']=cv_result['gates'][name]['pass'];gate['pass'] &=gate['training_holdout_pass']
            rec.log(0,scalar_points(reference,'parent'));rec.log(1,{**scalar_points(stat,'candidate'),'decision/adopted':int(gate['pass'])})
            print('PUBLIC',task,name,stat['overall'],gate,flush=True)
            return {'parent':reference,'candidate':stat,'fit':fit,'adoption':gate,'selected':'candidate' if gate['pass'] else 'parent',
                    'checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,task+'-'+name,{**config,'recipe':name,'parameters':recipe[name]},public)

if __name__=='__main__':main()
