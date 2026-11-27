"""Registered recovery experiment: train-side source-order and sensor-gain shifts."""
from pathlib import Path
import copy,json,os,sys,hashlib,time,subprocess
from datetime import UTC,datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import cold_parent,subset,rows,stages,measured,stage_gate
from run_takeover_study import metadata,record,scalar_points,CURRENT
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.contest_next_runtime import load_model
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.robust_gas import fit_robust_gas,enable_robust_gas
from zhixun.metrics import classification_metrics

RECIPES={
 'shape-mild':dict(share=.65,ridge=.1,noise=.02,transforms=('shape',)),
 'shape-strong':dict(share=.65,ridge=.1,noise=.06,transforms=('shape',)),
 'shape-conservative':dict(share=.5,ridge=.1,noise=.06,transforms=('shape',)),
 'shape-ensemble':dict(share=.65,ridge=.1,noise=.06,transforms=('shape','shape','shape')),
 'root-mild':dict(share=.65,ridge=.1,noise=.02,transforms=('root',)),
 'root-strong':dict(share=.65,ridge=.1,noise=.06,transforms=('root',)),
 'hybrid':dict(share=.65,ridge=.1,noise=.04,transforms=('shape','root')),
 'hybrid-conservative':dict(share=.5,ridge=.1,noise=.04,transforms=('shape','root')),
}

def main():
    official=load_model(ROOT/'data/A/checkpoint.npz')
    tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,'A') for s in ('train','validation')];verify_split(tr,va)
    raw=rows('A','train');order=np.array([r['meta']['source_index'] for r in raw])
    tg,vg=metadata('A','train'),metadata('A','validation');ts,vs=stages('A',raw),stages('A',rows('A','validation'))
    study=ROOT/'artifacts'/f'a-study-robust-recovery-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    config={'seed':42,'task':'A','code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'script_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/robust_gas.py'),
      'data':verify_inputs('A',ROOT),'recipes':RECIPES,'sampler_control':cfg['sampler_checkpoint_path'],
      'scope':'authorized_A_train_only_source_order_block_CV_and_synthetic_sensor_gain_stress_then_frozen_public',
      'limitation':'one training batch; source order and synthetic stress are proxies, not unseen real batch guarantees',
      'selection':'freeze at most top two CV-gated recipes before looking at unchanged batch2 public panel',
      'adoption_conditions':'CV clean acc/F1 within 1pp/1.5pp of both controls, shifted mean and worst F1 not worse; public F1/acc/worst source stage/Tol precision no worse than published; actual CPU saved',
      'new_annotations':0,'hidden_samples_used_for_fitting':0}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def cv(folder,rec):
        fold=np.zeros(len(tr.y),int)
        for label in range(6):
            ix=np.flatnonzero(tr.y==label);ix=ix[np.argsort(order[ix])]
            for i,block in enumerate(np.array_split(ix,3)):fold[block]=i
        names=('legacy','published',*RECIPES)
        predictions={s:{n:np.zeros((len(tr.y),6)) for n in names} for s in ('clean','gain-low','gain-high','gain-extreme')}
        evidence=[];costs={n:0. for n in names}
        for i in range(3):
            mask=fold==i;fit,held=subset(tr,~mask),subset(tr,mask)
            base=cold_parent('A',official,fit)
            models={'legacy':base,'published':fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0]}
            for n,r in RECIPES.items():
                start=time.process_time();models[n]=fit_robust_gas(base,fit.x,fit.y,**r)[0];costs[n]+=time.process_time()-start
            for j,(s,p) in enumerate(predictions.items()):
                stress=held.x if s=='clean' else held.x*np.exp(np.random.default_rng(7900+i*10+j).normal(0,[0,.04,.12,.2][j],128))
                for n,m in models.items():p[n][mask]=m.predict(stress)
            evidence.append({'fold':i,'fit_ids_sha256':hashlib.sha256(json.dumps(fit.ids).encode()).hexdigest(),'held_ids':held.ids})
            print('CV_FOLD',i+1,'/3',flush=True)
        metrics={s:{n:classification_metrics(p,tr.y,official.meta['classes'])[0] for n,p in v.items()} for s,v in predictions.items()}
        gates={};rank={}
        for n in RECIPES:
            c=metrics['clean'][n];checks={}
            for control in ('legacy','published'):
                a=metrics['clean'][control]
                checks[control+'_clean_accuracy']=c['accuracy']>=a['accuracy']-.01
                checks[control+'_clean_f1']=c['macro_f1']>=a['macro_f1']-.015
                new=[metrics[s][n]['macro_f1'] for s in metrics if s!='clean'];old=[metrics[s][control]['macro_f1'] for s in metrics if s!='clean']
                checks[control+'_shift_mean']=float(np.mean(new))>=float(np.mean(old))-1e-12
                checks[control+'_shift_worst']=min(new)>=min(old)-1e-12
            gates[n]={'pass':all(checks.values()),'checks':checks}
            v=[metrics[s][n]['macro_f1'] for s in metrics]
            rank[n]=.5*min(v)+.5*float(np.mean(v))
        ranking=sorted(RECIPES,key=lambda n:(gates[n]['pass'],rank[n]),reverse=True)
        for i,(s,v) in enumerate(metrics.items()):rec.log(i,scalar_points(v,s))
        rec.log(10,scalar_points(costs,'candidate_fit_cpu_seconds'))
        np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,**{s+'__'+n:p for s,v in predictions.items() for n,p in v.items()})
        print('RANK',[(n,gates[n]['pass'],round(rank[n],6)) for n in ranking],flush=True)
        return {'metrics':metrics,'gates':gates,'ranking':ranking,'rank_scores':rank,'partitions':evidence,'candidate_fit_cpu_seconds':costs}
    cv_result=record(study,'A-source-order-gain-CV',config,cv)
    frozen=cv_result['ranking'][:2];write_json(study/'frozen_recipes.json',frozen)
    parent=load_model(ROOT/cfg['selected_checkpoints']['A']);legacy=load_model(ROOT/'artifacts'/CURRENT['A'])
    for n in frozen:
        def public(folder,rec,n=n):
            ref=measured('A',parent,va,vg,vs);old=measured('A',legacy,va,vg,vs)
            start=time.process_time();candidate,fit=fit_robust_gas(parent,tr.x,tr.y,**RECIPES[n]);cpu=time.process_time()-start
            candidate.save(folder/'checkpoint.npz');restored=enable_robust_gas(load_model(folder/'checkpoint.npz'))
            np.testing.assert_array_equal(candidate.predict(va.x),restored.predict(va.x))
            stat=measured('A',restored,va,vg,vs)
            gate=stage_gate('A',ref,stat);gate['checks']['training_shift_holdout']=cv_result['gates'][n]['pass'];gate['pass']=all(gate['checks'].values())
            for i,(role,v) in enumerate((('official',measured('A',official,va,vg,vs)),('legacy',old),('published',ref),('candidate',stat))):rec.log(i,scalar_points(v,role))
            rec.log(10,{'decision/adopted':int(gate['pass']),'training/cpu_seconds':cpu})
            print('PUBLIC',n,stat['overall'],'ADOPT',gate['pass'],gate['checks'],flush=True)
            return {'metrics':{'legacy':old,'published':ref,'candidate':stat},'fit':fit,'fit_cpu_seconds':cpu,'adoption':gate,'checkpoint_sha256':digest(folder/'checkpoint.npz'),'selected':'candidate' if gate['pass'] else 'parent'}
        record(study,'A-'+n,{**config,'recipe':n,'parameters':RECIPES[n]},public)
    print('COMPLETE',study,flush=True)

if __name__=='__main__':main()
