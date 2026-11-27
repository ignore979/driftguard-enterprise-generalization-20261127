"""Train-ranked positive-correction trust limits, plus a fresh engine confirmation fold."""
from datetime import UTC,datetime
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
from run_phase2_models import rows,stages,measured,subset
from run_generalization_study import checks,controls
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.generalization_readout import fit_readout,enable_readout,KEY
from zhixun.data import digest,load_dataset,verify_inputs,write_json,verify_split
import numpy as np
RECIPES={f'share-{s:g}-up-{c:g}':{'share':s,'up_ceiling':c} for s in (.25,.5,1.) for c in (200.,250.,300.)}

def clone(model,p):
    m=copy.deepcopy(model);m.meta[KEY].update(p);return enable_readout(m)
def summary(m):return {k:m[k] for k in ('overall','near','stage_summary')}

def main():
    task='C';official=load_model(ROOT/'data/C/checkpoint.npz');cfg=json.loads((ROOT/'configs/enterprise_stage_floor_20261126.json').read_text(encoding='utf-8'))
    parent=load_model(ROOT/cfg['selected_checkpoints']['C']);tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',official,task) for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata(task,'train'),metadata(task,'validation');raw=rows(task,'train');ts,vs=stages(task,raw),stages(task,rows(task,'validation'))
    parents=ROOT/'artifacts/c-study-generalization-20261126T140131/C-train-CV'
    engine=np.array([f"{r['meta']['source_subset']}/{r['meta']['unit']}" for r in raw]);assign={}
    for source in np.unique(ts):
        keys=sorted(set(engine[ts==source]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
        for i,key in enumerate(keys):assign[key]=i%5
    fold_ids=np.array([assign[k] for k in engine])
    study=ROOT/'artifacts'/f'c-study-trust-readout-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':42,'recipes':RECIPES,'data':verify_inputs(task,ROOT),
       'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
       'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/generalization_readout.py'),
       'scope':'train-only engine selection folds0/1, frozen confirmation fold2, then public',
       'comparison':'confirmed phase2 parent vs train-only nonlinear correction capped only in its upward action',
       'adoption_conditions':'all main/NASA/near and worst-stage/long-life gates pass selection, new confirmation fold and fixed public',
       'rationale':'nonlinear positive correction at already high predictions magnified exponential risk; positive trust limits preserve parent without globally clipping it',
       'new_annotation_rows':0,'sampler_control':cfg['sampler_checkpoint_path'],
       'validation_fit_rows':0,'confirmation_fold_used_for_ranking':False}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    reference=measured(task,parent,va,vg,vs)
    def cv(folder,rec):
        evidence=[];accum={n:[] for n in ('reference',*RECIPES)};ys=[];xs=[];gs=[];ss=[]
        from run_phase2_models import Dataset
        for i in (0,1):
            mask=fold_ids==i;fit,held=subset(tr,~mask),subset(tr,mask);base=load_model(parents/f'fold_{i}_parent.npz')
            model,_=fit_readout(base,fit.x,fit.y,feature_mode='condition',target='residual',share=1.)
            model.save(folder/f'fold_{i}_readout.npz');accum['reference'].append(base.predict(held.x));ys.append(held.y);xs.append(held.x);gs.append(tg[mask]);ss.append(ts[mask])
            stat={}
            for n,p in RECIPES.items():
                cand=clone(model,p);accum[n].append(cand.predict(held.x));stat[n]=measured(task,cand,held,tg[mask],ts[mask])
                rec.log(i,scalar_points(summary(stat[n]),f'fold_{i}/{n}'))
            evidence.append({'fold':i,'fit_engines':sorted(set(tg[~mask])),'held_engines':sorted(set(tg[mask])),'metrics':stat})
        data=Dataset(tuple(str(i) for i in range(sum(map(len,ys)))),np.concatenate(xs),np.concatenate(ys),frozenset())
        groups,phase=np.concatenate(gs),np.concatenate(ss)
        from run_takeover_study import evaluate
        from zhixun.c_model import c_metrics
        metrics={}
        class Prediction:
            meta=official.meta
            def __init__(self,p):self.p=p
            def predict(self,x):return self.p
        for n,values in accum.items():
            p=np.concatenate(values);m=evaluate(task,Prediction(p),data,groups);by={g:c_metrics(p[phase==g],data.y[phase==g]) for g in np.unique(phase)}
            m.update(stages=by,stage_summary={'count':len(by),'worst_main':max(v['rmse'] for v in by.values()),'equal_weight_mean_main':float(np.mean([v['rmse'] for v in by.values()]))});metrics[n]=m
        gates={n:checks(task,metrics['reference'],metrics[n]) for n in RECIPES}
        ranking=sorted(RECIPES,key=lambda n:(gates[n]['pass'],-(metrics[n]['overall']['rmse']/metrics['reference']['overall']['rmse']+.15*np.log1p(metrics[n]['overall']['nasa_reference_sum']/metrics['reference']['overall']['nasa_reference_sum']))),reverse=True)
        rec.log(99,scalar_points({k:summary(v) for k,v in metrics.items()},'aggregate_holdout'))
        print('RANK',[(n,gates[n]['pass'],metrics[n]['overall']['rmse'],metrics[n]['overall']['nasa_reference_sum']) for n in ranking],flush=True)
        return {'metrics':metrics,'gates':gates,'ranking':ranking,'folds':evidence}
    selection=record(study,'C-trust-train-CV',config,cv);frozen=selection['ranking'][:2];write_json(study/'frozen_recipes.json',frozen)
    def confirm(folder,rec):
        mask=fold_ids==2;fit,held=subset(tr,~mask),subset(tr,mask);base=controls(task,official,fit);base.save(folder/'parent.npz')
        model,_=fit_readout(base,fit.x,fit.y,feature_mode='condition',target='residual',share=1.);model.save(folder/'readout.npz')
        ref=measured(task,base,held,tg[mask],ts[mask]);stat={};gates={}
        for i,n in enumerate(frozen):
            stat[n]=measured(task,clone(model,RECIPES[n]),held,tg[mask],ts[mask]);gates[n]=checks(task,ref,stat[n])
            rec.log(i,scalar_points(summary(stat[n]),n));print('CONFIRM',n,stat[n]['overall'],gates[n],flush=True)
        return {'reference':ref,'metrics':stat,'gates':gates,'held_engines':sorted(set(tg[mask])),'fit_engines':sorted(set(tg[~mask]))}
    confirmation=record(study,'C-trust-confirmation',{**config,'frozen_recipes':frozen},confirm)
    # The full-training tree is identical across trust recipes; fit only once.
    model,_=fit_readout(parent,tr.x,tr.y,feature_mode='condition',target='residual',share=1.)
    for n in frozen:
        def public(folder,rec,n=n):
            cand=clone(model,RECIPES[n]);cand.save(folder/'checkpoint.npz');restored=enable_readout(load_model(folder/'checkpoint.npz'))
            np.testing.assert_array_equal(cand.predict(va.x),restored.predict(va.x));stat=measured(task,restored,va,vg,vs);gate=checks(task,reference,stat)
            gate['training_selection']=selection['gates'][n]['pass'];gate['training_confirmation']=confirmation['gates'][n]['pass'];gate['pass'] &=gate['training_selection'] and gate['training_confirmation']
            rec.log(0,scalar_points(reference,'parent'));rec.log(1,{**scalar_points(stat,'candidate'),'decision/adopted':int(gate['pass'])})
            print('PUBLIC',n,stat['overall'],gate,flush=True)
            return {'parent':reference,'candidate':stat,'adoption':gate,'selected':'candidate' if gate['pass'] else 'parent'}
        record(study,'C-'+n,{**config,'recipe':n,'parameters':RECIPES[n]},public)

if __name__=='__main__':main()
