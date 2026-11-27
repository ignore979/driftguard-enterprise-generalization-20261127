"""Freeze small anchored mixture weights on training-side CV before public validation."""
from pathlib import Path
from datetime import UTC,datetime
import hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,cold_parent,measured,stage_gate
from run_takeover_study import metadata,record,scalar_points
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.contest_next_runtime import load_model
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.gas_guarded_mixture import fit_anchored,enable_anchored
from zhixun.metrics import classification_metrics
RECIPES={f'{aux}-alpha-{a:g}':dict(auxiliary=aux,alpha=a) for aux in ('ensemble','hybrid') for a in (.05,.1,.2)}
def main():
    initial=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',initial,'A') for s in ('train','validation')];verify_split(tr,va)
    raw=rows('A','train');order=np.array([r['meta']['source_index'] for r in raw]);tg,vg=metadata('A','train'),metadata('A','validation');ts,vs=stages('A',raw),stages('A',rows('A','validation'))
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    study=ROOT/'artifacts'/f'a-study-anchored-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'A','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/gas_guarded_mixture.py'),'data':verify_inputs('A',ROOT),'recipes':RECIPES,
      'scope':'train-only class/source-order CV plus additive/multiplicative stress, freeze two then public',
      'adoption_conditions':'CV clean accuracy/F1 noninferior by 1pp/1.5pp; stressed mean/worst F1 no worse; public strict F1, accuracy/worst source/Tol precision no worse',
      'comparison':'preserved published logits vs small 5/10/20 percent auxiliary mixture; no full head replacement',
      'new_annotations':0,'sampler_control':cfg['sampler_checkpoint_path'],'public_fit_rows':0,'hidden_fit_rows':0,
      'limitation':'one training batch only; public batch2 reused for development, no hidden-generalization claim'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def cv(folder,rec):
        fold=np.zeros(len(tr.y),int)
        for label in range(6):
            ix=np.flatnonzero(tr.y==label);ix=ix[np.argsort(order[ix])]
            for i,b in enumerate(np.array_split(ix,3)):fold[b]=i
        kinds=('clean','gain','offset','gain-offset');pred={s:{n:np.zeros((len(tr.y),6)) for n in ('published',*RECIPES)} for s in kinds};evidence=[]
        for i in range(3):
            mask=fold==i;fit,held=subset(tr,~mask),subset(tr,mask);base=cold_parent('A',initial,fit)
            base=fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0];models={'published':base}
            for n,r in RECIPES.items():models[n]=fit_anchored(base,fit.x,fit.y,**r)[0]
            scale=np.maximum(np.median(np.abs(fit.x),axis=0),1e-8);rng=np.random.default_rng(5849+i);gain=np.exp(rng.normal(0,.12,128));offset=scale*rng.normal(0,.03,128)
            for s,x in zip(kinds,(held.x,held.x*gain,held.x+offset,held.x*gain+offset)):
                for n,m in models.items():pred[s][n][mask]=m.predict(x)
            evidence.append({'fold':i,'held_ids':held.ids,'fit_ids_sha256':hashlib.sha256(json.dumps(fit.ids).encode()).hexdigest()})
        metrics={s:{n:classification_metrics(p,tr.y,initial.meta['classes'])[0] for n,p in v.items()} for s,v in pred.items()};gates={};scores={}
        for n in RECIPES:
            a,b=metrics['clean']['published'],metrics['clean'][n];old=[metrics[s]['published']['macro_f1'] for s in kinds if s!='clean'];new=[metrics[s][n]['macro_f1'] for s in kinds if s!='clean']
            checks={'clean_accuracy':b['accuracy']>=a['accuracy']-.01,'clean_F1':b['macro_f1']>=a['macro_f1']-.015,'stress_mean':np.mean(new)>=np.mean(old),'stress_worst':min(new)>=min(old)}
            gates[n]={'pass':all(checks.values()),'checks':{k:bool(v) for k,v in checks.items()}};scores[n]=.4*b['macro_f1']+.3*float(np.mean(new))+.3*min(new)
        ranking=sorted(RECIPES,key=lambda n:(not gates[n]['pass'],-scores[n]));print('RANK',[(n,gates[n]['pass'],scores[n]) for n in ranking],flush=True)
        for i,(s,v) in enumerate(metrics.items()):rec.log(i,scalar_points(v,s))
        return {'metrics':metrics,'gates':gates,'ranking':ranking,'partitions':evidence}
    selected=record(study,'A-anchored-training-CV',config,cv);frozen=selected['ranking'][:2];write_json(study/'frozen_recipes.json',frozen)
    for n in frozen:
        def public(folder,rec,n=n):
            parent=load_model(ROOT/cfg['selected_checkpoints']['A']);ref=measured('A',parent,va,vg,vs);m,info=fit_anchored(parent,tr.x,tr.y,**RECIPES[n])
            m.save(folder/'checkpoint.npz');restored=enable_anchored(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(restored.predict(va.x),m.predict(va.x))
            stat=measured('A',restored,va,vg,vs);g=stage_gate('A',ref,stat);g['checks']['training_CV']=selected['gates'][n]['pass'];g['pass']=all(g['checks'].values())
            rec.log(0,scalar_points(ref,'published'));rec.log(1,{**scalar_points(stat,'candidate'),'decision/adopted':int(g['pass'])})
            print('PUBLIC',n,stat['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':stat,'gate':g,'fit':info,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'A-'+n,{**config,'recipe':n,'parameters':RECIPES[n]},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
