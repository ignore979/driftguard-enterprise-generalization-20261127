"""Freeze density-head recipes on training-side class/source CV before public verification."""
import json
from datetime import UTC,datetime
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
from run_phase2_models import rows,stages,subset,cold_parent,measured,stage_gate
from run_stage_calibration import aggregate
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.gas_density import fit_density,enable_density
from zhixun.data import digest,load_dataset,verify_inputs,verify_split,write_json
import numpy as np
RECIPES={**{f'toluene-density-{v:g}':dict(alpha=v,shrink=.5,toluene_only=True) for v in (.5,1.,2.,4.)},
         **{f'all-density-{v:g}':dict(alpha=v,shrink=.5,toluene_only=False) for v in (1.,2.)},
         **{f'toluene-shrink80-{v:g}':dict(alpha=v,shrink=.8,toluene_only=True) for v in (2.,4.)}}

def main():
    global RECIPES
    RECIPES={f'relative-a{a:g}-m{m:g}':dict(alpha=a,shrink=.5,toluene_only=True,relative_only=True,relative_margin=m) for a in (.5,1.,2.,4.) for m in (0.,.5)}
    task='A';official=load_model(ROOT/'data/A/checkpoint.npz')
    cfg=json.loads((ROOT/'configs/enterprise_stage_floor_20261126.json').read_text(encoding='utf-8'))
    parent=load_model(ROOT/cfg['selected_checkpoints'][task])
    tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,task) for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata(task,'train'),metadata(task,'validation');raw=rows(task,'train');ts,vs=stages(task,raw),stages(task,rows(task,'validation'))
    study=ROOT/'artifacts'/f'a-study-relative-verifier-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'A','seed':42,'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/gas_density.py'),
       'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
       'data':verify_inputs(task,ROOT),'recipes':RECIPES,'comparison':'confirmed calibrated parent vs relative Tol density verifier; absolute outlierness alone is insufficient under gain drift','scope':'train_only_source_order_class_stratified_CV_then_frozen_public',
       'parent_checkpoint_sha256':digest(ROOT/cfg['selected_checkpoints']['A']),
       'adoption_conditions':'clean CV accuracy >= parent-1pp and F1 >= parent-1.5pp; gain-stress F1 and worst block nonregression; public F1 improves, accuracy and Tol precision/worst block nondecreasing',
       'selection':'rank by clean and independent fixed gain-stress CV only; at most two recipes see public',
       'sampler_control':cfg['sampler_checkpoint_path'],'new_annotation_rows':0}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    reference=measured(task,parent,va,vg,vs)
    def cv(folder,rec):
        ids=np.zeros(len(tr.y),int);order=np.array([r['meta']['source_index'] for r in raw])
        for label in range(6):
            local=np.flatnonzero(tr.y==label);local=local[np.argsort(order[local])]
            for i,block in enumerate(np.array_split(local,3)):ids[block]=i
        clean={n:np.zeros((len(tr.y),6)) for n in ('reference',*RECIPES)};stress={n:np.zeros_like(p) for n,p in clean.items()};evidence=[]
        for i in range(3):
            mask=ids==i;fit,held=subset(tr,~mask),subset(tr,mask)
            base=cold_parent(task,official,fit);base=fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0]
            gain=np.exp(np.random.default_rng(7919+i).normal(0,.12,size=tr.x.shape[1]))*2
            clean['reference'][mask]=base.predict(held.x);stress['reference'][mask]=base.predict(held.x*gain)
            for name,settings in RECIPES.items():
                model,_=fit_density(base,fit.x,fit.y,**settings)
                clean[name][mask]=model.predict(held.x);stress[name][mask]=model.predict(held.x*gain)
            evidence.append({'fold':i,'fit_ids_sha256':__import__('hashlib').sha256(json.dumps(fit.ids).encode()).hexdigest(),'held_ids':held.ids})
        clean={n:aggregate(task,p,tr,tg,ts,official) for n,p in clean.items()};stress={n:aggregate(task,p,tr,tg,ts,official) for n,p in stress.items()}
        gates={}
        for n in RECIPES:
            a,b=clean['reference']['overall'],clean[n]['overall'];checks={
                'clean_acc_noninferior':b['accuracy']>=a['accuracy']-.01,'clean_f1_noninferior':b['macro_f1']>=a['macro_f1']-.015,
                'stress_f1_not_worse':stress[n]['overall']['macro_f1']>=stress['reference']['overall']['macro_f1'],
                'stress_worst_not_worse':stress[n]['stage_summary']['worst_main']>=stress['reference']['stage_summary']['worst_main']-1e-10}
            gates[n]={'pass':all(checks.values()),'checks':checks}
        ranking=sorted(RECIPES,key=lambda n:(gates[n]['pass'],clean[n]['overall']['macro_f1']+stress[n]['overall']['macro_f1']),reverse=True)
        rec.log(0,scalar_points(clean,'clean'));rec.log(1,scalar_points(stress,'gain_stress'))
        print('RANK',[(n,gates[n]['pass']) for n in ranking],flush=True)
        return {'clean':clean,'gain_stress':stress,'gates':gates,'ranking':ranking,'partitions':evidence}
    cv_result=record(study,'A-density-train-CV',config,cv);frozen=cv_result['ranking'][:2];write_json(study/'frozen_recipes.json',frozen)
    for name in frozen:
        def public(folder,rec,name=name):
            model,fit=fit_density(parent,tr.x,tr.y,**RECIPES[name]);model.save(folder/'checkpoint.npz')
            restored=enable_density(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x))
            stat=measured(task,restored,va,vg,vs);gate=stage_gate(task,reference,stat)
            gate['training_holdout_pass']=cv_result['gates'][name]['pass'];gate['pass'] &=gate['training_holdout_pass']
            rec.log(0,scalar_points(reference,'parent'));rec.log(1,{**scalar_points(stat,'candidate'),'decision/adopted':int(gate['pass'])})
            print('PUBLIC',name,stat['overall'],gate,flush=True)
            return {'parent':reference,'candidate':stat,'fit':fit,'adoption':gate,'selected':'candidate' if gate['pass'] else 'parent'}
        record(study,'A-'+name,{**config,'recipe':name,'parameters':RECIPES[name]},public)

if __name__=='__main__':main()
