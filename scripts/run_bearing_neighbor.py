"""Registered nine-bearing CV of input-only uncertainty shrinkage before public testing."""
from datetime import UTC,datetime
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
from run_phase2_models import rows,stages,measured,subset
from run_generalization_study import checks
from run_stage_calibration import aggregate
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.bearing_neighbor_readout import fit_neighbor,enable_neighbor
from zhixun.data import digest,load_dataset,verify_inputs,write_json,verify_split
import numpy as np
RECIPES={f'{m}-k{k}-s{s:g}':dict(neighbors=k,share=s,feature_mode=m) for m in ('physical','full') for k in (8,32) for s in (.25,.75)}

def main():
    task='B';official=load_model(ROOT/'data/B/checkpoint.npz')
    cfg=json.loads((ROOT/'configs/enterprise_stage_floor_20261126.json').read_text(encoding='utf-8'))
    parent=load_model(ROOT/cfg['selected_checkpoints']['B'])
    tr,va=[load_dataset(ROOT/f'data/B/{s}.jsonl',official,task) for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata(task,'train'),metadata(task,'validation');ts,vs=stages(task,rows(task,'train')),stages(task,rows(task,'validation'))
    parents=ROOT/'artifacts/b-study-generalization-20261126T135751/B-train-CV'
    config={'task':'B','seed':42,'recipes':RECIPES,'data':verify_inputs(task,ROOT),
       'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
       'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/bearing_neighbor_readout.py'),
       'comparison':'phase2 failure safety parent vs compact physical-neighbor target readout with the same failure guard',
       'parent_checkpoint_sha256':digest(ROOT/cfg['selected_checkpoints']['B']),
       'scope':'nine-bearing leave-one-out then frozen public; no device IDs used for inference',
       'reuse':'exact saved fold-specific cold parents; no held-device fitting or baseline retraining',
       'fold_parent_hashes':{p.name:digest(p) for p in parents.glob('fold_*_parent.npz')},
       'adoption_conditions':'overall, MAE, worst bearing, near-failure RMSE/P95 and long-life RMSE gates on training holdout and public',
       'new_annotation_rows':0,'sampler_control':cfg['sampler_checkpoint_path']}
    study=ROOT/'artifacts'/f'b-study-neighbor-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    reference=measured(task,parent,va,vg,vs)
    def cv(folder,rec):
        pred={n:np.zeros(len(tr.y)) for n in ('reference',*RECIPES)}
        evidence=[]
        for i,g in enumerate(np.unique(tg)):
            mask=tg==g;fit,held=subset(tr,~mask),subset(tr,mask);base=load_model(parents/f'fold_{i}_parent.npz')
            pred['reference'][mask]=base.predict(held.x)
            for name,settings in RECIPES.items():
                model,_=fit_neighbor(base,fit.x,fit.y,groups=tg[~mask],**settings);pred[name][mask]=model.predict(held.x)
            evidence.append({'fold':i,'held_device':g,'fit_devices':sorted(set(tg[~mask])),'fit_rows':len(fit.y),'held_rows':len(held.y)})
        metrics={n:aggregate(task,p,tr,tg,ts,official) for n,p in pred.items()}
        gates={n:checks(task,metrics['reference'],metrics[n]) for n in RECIPES}
        ranking=sorted(RECIPES,key=lambda n:(gates[n]['pass'],-(metrics[n]['overall']['rmse']+metrics[n]['stage_summary']['worst_main'])),reverse=True)
        rec.log(0,scalar_points(metrics,'holdout'));np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,**pred)
        print('RANK',[(n,gates[n]['pass'],metrics[n]['overall']['rmse'],metrics[n]['stage_summary']['worst_main']) for n in ranking],flush=True)
        return {'metrics':metrics,'gates':gates,'ranking':ranking,'folds':evidence}
    result=record(study,'B-neighbor-train-CV',config,cv);frozen=result['ranking'][:2];write_json(study/'frozen_recipes.json',frozen)
    for name in frozen:
        def public(folder,rec,name=name):
            model,fit=fit_neighbor(parent,tr.x,tr.y,groups=tg,**RECIPES[name]);model.save(folder/'checkpoint.npz')
            restored=enable_neighbor(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x))
            stat=measured(task,restored,va,vg,vs);gate=checks(task,reference,stat)
            gate['training_holdout_pass']=result['gates'][name]['pass'];gate['pass'] &=gate['training_holdout_pass']
            rec.log(0,scalar_points(reference,'parent'));rec.log(1,{**scalar_points(stat,'candidate'),'decision/adopted':int(gate['pass'])})
            print('PUBLIC',name,stat['overall'],gate,flush=True)
            return {'parent':reference,'candidate':stat,'adoption':gate,'fit':fit,'selected':'candidate' if gate['pass'] else 'parent'}
        record(study,'B-'+name,{**config,'recipe':name,'parameters':RECIPES[name]},public)

if __name__=='__main__':main()
