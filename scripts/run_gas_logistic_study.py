"""Train-only class/source-order selection of balanced logistic readouts."""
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
from zhixun.gas_logistic import fit_logistic,enable_logistic
from zhixun.metrics import classification_metrics
RECIPES={f'l2-{p:g}-mix-{s:g}':dict(l2=p,share=s) for p in (.003,.03,.3) for s in (.65,.85)}
def main():
    initial=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',initial,'A') for s in ('train','validation')];verify_split(tr,va)
    raw=rows('A','train');order=np.array([r['meta']['source_index'] for r in raw]);tg,vg=metadata('A','train'),metadata('A','validation');ts,vs=stages('A',raw),stages('A',rows('A','validation'))
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    study=ROOT/'artifacts'/f'a-study-logistic-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'A','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/gas_logistic.py'),'data':verify_inputs('A',ROOT),'recipes':RECIPES,
      'scope':'train-only class/source-order CV and additive/multiplicative stress; freeze top2 then public batch2',
      'adoption_conditions':'clean acc within 1pp/F1 within 1.5pp of published control; stress mean/worst F1 no worse; public strict F1 improvement and accuracy/worst source stage/Tol precision no worse',
      'selection':'mean plus worst synthetic stress F1 and clean F1; no public fitting; no true multi-batch training holdout available',
      'new_annotations':0,'sampler_control':cfg['sampler_checkpoint_path'],'hidden_fit_rows':0,'public_fit_rows':0}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def cv(folder,rec):
        fold=np.zeros(len(tr.y),int)
        for label in range(6):
            ix=np.flatnonzero(tr.y==label);ix=ix[np.argsort(order[ix])]
            for i,block in enumerate(np.array_split(ix,3)):fold[block]=i
        kinds=('clean','gain','offset','gain-offset')
        pred={s:{n:np.zeros((len(tr.y),6)) for n in ('legacy','published',*RECIPES)} for s in kinds}
        costs={n:0. for n in RECIPES};evidence=[]
        for i in range(3):
            mask=fold==i;fit,held=subset(tr,~mask),subset(tr,mask);base=cold_parent('A',initial,fit)
            models={'legacy':base,'published':fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0]}
            for n,r in RECIPES.items():
                start=time.process_time();models[n]=fit_logistic(base,fit.x,fit.y,**r)[0];costs[n]+=time.process_time()-start
            scale=np.maximum(np.median(np.abs(fit.x),axis=0),1e-8);rng=np.random.default_rng(5849+i);gain=np.exp(rng.normal(0,.12,128));offset=scale*rng.normal(0,.03,128)
            for s,x in zip(kinds,(held.x,held.x*gain,held.x+offset,held.x*gain+offset)):
                for n,m in models.items():pred[s][n][mask]=m.predict(x)
            evidence.append({'fold':i,'held_ids':held.ids,'fit_ids_sha256':hashlib.sha256(json.dumps(fit.ids).encode()).hexdigest()});print('CV_FOLD',i+1,flush=True)
        metrics={s:{n:classification_metrics(p,tr.y,initial.meta['classes'])[0] for n,p in v.items()} for s,v in pred.items()}
        gates={};scores={}
        for n in RECIPES:
            a,b=metrics['clean']['published'],metrics['clean'][n];old=[metrics[s]['published']['macro_f1'] for s in kinds if s!='clean'];new=[metrics[s][n]['macro_f1'] for s in kinds if s!='clean']
            checks={'clean_acc_noninferior':b['accuracy']>=a['accuracy']-.01,'clean_F1_noninferior':b['macro_f1']>=a['macro_f1']-.015,'stress_mean_not_worse':np.mean(new)>=np.mean(old),'stress_worst_not_worse':min(new)>=min(old)}
            gates[n]={'pass':all(checks.values()),'checks':{k:bool(v) for k,v in checks.items()}};scores[n]=.4*b['macro_f1']+.3*float(np.mean(new))+.3*min(new)
        ranking=sorted(RECIPES,key=lambda n:(not gates[n]['pass'],-scores[n]));print('RANK',[(n,gates[n]['pass'],scores[n]) for n in ranking],flush=True)
        for i,(s,v) in enumerate(metrics.items()):rec.log(i,scalar_points(v,s))
        rec.log(10,scalar_points(costs,'fit_cpu'));np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,**{s+'__'+n:p for s,v in pred.items() for n,p in v.items()})
        return {'metrics':metrics,'gates':gates,'ranking':ranking,'partitions':evidence,'fit_cpu':costs}
    selected=record(study,'A-logistic-training-CV',config,cv);frozen=selected['ranking'][:2];write_json(study/'frozen_recipes.json',frozen)
    for n in frozen:
        def public(folder,rec,n=n):
            parent=load_model(ROOT/cfg['selected_checkpoints']['A']);ref=measured('A',parent,va,vg,vs);m,info=fit_logistic(parent,tr.x,tr.y,**RECIPES[n])
            m.save(folder/'checkpoint.npz');restored=enable_logistic(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x))
            stat=measured('A',restored,va,vg,vs);g=stage_gate('A',ref,stat);g['checks']['training_CV']=selected['gates'][n]['pass'];g['pass']=all(g['checks'].values())
            rec.log(0,scalar_points(ref,'published'));rec.log(1,{**scalar_points(stat,'candidate'),'decision/adopted':int(g['pass'])})
            print('PUBLIC',n,stat['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':stat,'gate':g,'fit':info,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'A-'+n,{**config,'recipe':n,'parameters':RECIPES[n]},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
