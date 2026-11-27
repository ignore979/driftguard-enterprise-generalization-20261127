"""Registered follow-up: gain-shift robustness and bearing high-confidence safety."""
import argparse
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
import numpy as np
from run_phase2_models import (rows,stages,measured,stage_gate,cold_parent,subset,load_model,metadata,Dataset,
                              record,scalar_points,evaluate,classification_metrics,measure_b,digest,write_json,verify_inputs,verify_split,load_dataset)
from zhixun.stage_calibration import fit_gas_calibration,fit_bearing_safety,enable_calibration

A_RECIPES={'blend-85':dict(noise=0.,share=.85,toluene_penalty=0.),
           'blend-100':dict(noise=0.,share=1.,toluene_penalty=0.),
           'blend-85-tol05':dict(noise=0.,share=.85,toluene_penalty=.5),
           'blend-100-tol05':dict(noise=0.,share=1.,toluene_penalty=.5),
           'blend-85-tol1':dict(noise=0.,share=.85,toluene_penalty=1.),
           'gain04-tol05':dict(noise=.04,share=.85,toluene_penalty=.5),
           'gain10-tol05':dict(noise=.1,share=.85,toluene_penalty=.5),
           'gain10-pure':dict(noise=.1,share=1.,toluene_penalty=0.)}
B_RECIPES={'safety-50':dict(threshold=.5,strength=.75),'safety-75':dict(threshold=.75,strength=.75),
           'safety-90':dict(threshold=.9,strength=.75)}

def aggregate(task,p,data,groups,phase,official):
    class Prediction:
        def __init__(self):self.meta=official.meta
        def predict(self,x):return p
    stats=evaluate(task,Prediction(),data,groups);s={}
    for g in np.unique(phase):
        mask=phase==g
        s[g]=classification_metrics(p[mask],data.y[mask],official.meta['classes'])[0] if task=='A' else measure_b(p[mask],data.y[mask])['overall']
    v=[r['macro_f1' if task=='A' else 'rmse'] for r in s.values()]
    stats.update(stages=s,stage_summary={'count':len(s),'worst_main':min(v) if task=='A' else max(v),'equal_weight_mean_main':float(np.mean(v))})
    return stats

def main():
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=('A','B'))
    ap.add_argument('--focus-toluene',action='store_true');ap.add_argument('--parent',type=Path)
    args=ap.parse_args();task=args.task
    official=load_model(ROOT/f'data/{task}/checkpoint.npz');selected=json.loads((ROOT/'configs/enterprise_takeover_20261125.json').read_text(encoding='utf-8'))
    parent_file=args.parent.resolve() if args.parent else ROOT/selected['selected_checkpoints'][task]
    current=enable_calibration(load_model(parent_file));tr,va=[load_dataset(ROOT/f'data/{task}/{s}.jsonl',official,task) for s in ('train','validation')]
    verify_split(tr,va);tg,vg=metadata(task,'train'),metadata(task,'validation');raw=rows(task,'train');ts,vs=stages(task,raw),stages(task,rows(task,'validation'))
    recipes=A_RECIPES if task=='A' else B_RECIPES
    if args.focus_toluene:
        if task!='A':raise ValueError('Toluene calibration is A only')
        recipes={f'gain04-tol{p:g}':dict(noise=.04,share=.85,toluene_penalty=p) for p in (1.,2.,4.,6.)}
    build=fit_gas_calibration if task=='A' else fit_bearing_safety
    out=ROOT/'artifacts'/f'{task.lower()}-study-stage-calibration-{datetime.now(UTC):%Y%m%dT%H%M%S}';out.mkdir()
    config={'task':task,'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/stage_calibration.py'),
            'data':verify_inputs(task,ROOT),'scope':'authorized_public_validation_and_separate_training_CV',
            'recipes':recipes,'comparison':'explicit confirmed parent vs train_CV_selected_candidates',
            'parent_checkpoint_sha256':digest(parent_file),'parent_checkpoint_path':str(parent_file),
            'focused_toluene_trial':args.focus_toluene,
            'adoption_conditions':'strict public main/accuracy/risk/worst-stage gates AND registered training-side CV screen',
            'cv_A_noninferiority':'clean accuracy >= baseline-0.01; macro-F1 >= baseline-0.015; gain-shift F1 and worst-stage nonregression',
            'gain_stress':'held training rows multiplied by fixed virtual-batch feature gains, exp(N(0,.12))*2; seed 7919+fold',
            'selection':'best training-CV recipe and best nonzero-toluene-penalty family for A; best two for B; frozen before public evaluation',
            'new_human_annotation_rows':0,'sampler_control':selected['sampler_checkpoint_path']}
    write_json(out/'registration.json',config);print('STUDY',out,flush=True)
    reference=measured(task,current,va,vg,vs)
    def cv(folder,rec):
        if task=='A':
            ids=np.zeros(len(tr.y),int);order=np.array([r['meta']['source_index'] for r in raw])
            for label in range(6):
                local=np.flatnonzero(tr.y==label);local=local[np.argsort(order[local])]
                for i,block in enumerate(np.array_split(local,3)):ids[block]=i
            folds=[ids==i for i in range(3)]
        else:folds=[tg==g for g in np.unique(tg)]
        predictions={k:np.zeros((len(tr.y),6)) if task=='A' else np.zeros(len(tr.y)) for k in ('reference',*recipes)}
        stress={k:np.zeros_like(p) for k,p in predictions.items()};partitions=[]
        for i,mask in enumerate(folds):
            fit,held=subset(tr,~mask),subset(tr,mask);base=cold_parent(task,official,fit)
            if args.focus_toluene:
                base=fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=.5)[0]
            gain=np.exp(np.random.default_rng(7919+i).normal(0,.12,size=tr.x.shape[1]))*2
            sx=held.x*gain if task=='A' else held.x
            predictions['reference'][mask]=base.predict(held.x);stress['reference'][mask]=base.predict(sx)
            for name,recipe in recipes.items():
                model,_=build(base,fit.x,fit.y,**recipe);predictions[name][mask]=model.predict(held.x);stress[name][mask]=model.predict(sx)
            partitions.append({'fold':i,'held_ids':held.ids,'fit_ids_sha256':__import__('hashlib').sha256(json.dumps(fit.ids).encode()).hexdigest()})
            print('CV',task,i+1,len(folds),flush=True)
        clean={n:aggregate(task,p,tr,tg,ts,official) for n,p in predictions.items()};shift={n:aggregate(task,p,tr,tg,ts,official) for n,p in stress.items()};gates={}
        for name in recipes:
            if task=='A':
                a,b=clean['reference']['overall'],clean[name]['overall'];checks={'clean_accuracy_noninferior':b['accuracy']>=a['accuracy']-.01,
                    'clean_f1_noninferior':b['macro_f1']>=a['macro_f1']-.015,
                    'gain_shift_f1_not_worse':shift[name]['overall']['macro_f1']>=shift['reference']['overall']['macro_f1'],
                    'gain_shift_worst_not_worse':shift[name]['stage_summary']['worst_main']>=shift['reference']['stage_summary']['worst_main']-1e-10}
                gates[name]={'pass':all(checks.values()),'checks':checks}
            else:gates[name]=stage_gate(task,clean['reference'],clean[name])
        def score(name):
            if task=='A':return .5*clean[name]['overall']['macro_f1']+.5*shift[name]['overall']['macro_f1']+.1*shift[name]['stage_summary']['worst_main']
            return -(clean[name]['overall']['rmse']/clean['reference']['overall']['rmse']+clean[name]['stage_summary']['worst_main']/clean['reference']['stage_summary']['worst_main'])
        ranking=sorted(recipes,key=lambda n:(gates[n]['pass'],score(n)),reverse=True)
        selected_names=ranking[:2]
        if task=='A':
            focused=next(n for n in ranking if recipes[n]['toluene_penalty']>0)
            selected_names=[ranking[0],focused] if ranking[0]!=focused else ranking[:2]
        rec.log(0,scalar_points(clean,'clean'));rec.log(1,scalar_points(shift,'gain_shift'))
        np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,**predictions)
        print('RANKING',task,[(n,gates[n]['pass']) for n in ranking],flush=True)
        return {'scope':'training_side_CV_only','clean':clean,'gain_shift':shift,'gates':gates,'ranking':ranking,'selected_recipes':selected_names,'partitions':partitions}
    selected_cv=record(out,f'{task}-train-CV',config,cv);write_json(out/'frozen_recipes.json',selected_cv['selected_recipes'])
    for name in selected_cv['selected_recipes']:
        def candidate(folder,rec,name=name):
            model,audit=build(current,tr.x,tr.y,**recipes[name]);model.save(folder/'checkpoint.npz');restored=enable_calibration(load_model(folder/'checkpoint.npz'))
            np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x));stats=measured(task,restored,va,vg,vs)
            decision=stage_gate(task,reference,stats);decision['training_CV_gate']=selected_cv['gates'][name]['pass'];decision['pass'] &=decision['training_CV_gate']
            rec.log(0,scalar_points(reference,'parent'));rec.log(1,{**scalar_points(stats,'candidate'),'decision/adopted':int(decision['pass'])})
            print('PUBLIC',task,name,stats['overall'],decision,flush=True)
            return {'parent':reference,'candidate':stats,'fit':audit,'adoption':decision,'selected':'candidate' if decision['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(out,f'{task}-{name}',{**config,'recipe':name,'parameters':recipes[name]},candidate)

if __name__=='__main__':main()
