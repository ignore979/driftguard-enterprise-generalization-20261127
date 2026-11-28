"""Freeze gain-scheme on train-only source blocks and independent gain stress."""
from pathlib import Path
from datetime import datetime,UTC
import os,copy,hashlib,json,sys,time,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import cold_parent,subset,rows,stages,measured
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.gas_gain_scheme import fit_gain_scheme
from zhixun.metrics import classification_metrics
RECIPES={
 'paired-independent04':dict(noise=.04,group_size=1,symmetric=True,share=.85),
 'paired-group8-04':dict(noise=.04,group_size=8,symmetric=True,share=.85),
 'paired-group8-02':dict(noise=.02,group_size=8,symmetric=True,share=.85),
 'paired-group16-04':dict(noise=.04,group_size=16,symmetric=True,share=.85),
 'paired-group16-02':dict(noise=.02,group_size=16,symmetric=True,share=.85),
 'paired-group8-share75':dict(noise=.04,group_size=8,symmetric=True,share=.75),
 'independent02-share80':dict(noise=.02,group_size=1,symmetric=False,share=.8),
 'paired-independent02-share80':dict(noise=.02,group_size=1,symmetric=True,share=.8)}

def main():
    official=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,'A') for s in ('train','validation')];verify_split(tr,va)
    order=np.array([r['meta']['source_index'] for r in rows('A','train')]);fold=np.zeros(len(tr.y),int)
    for c in range(6):
        ix=np.flatnonzero(tr.y==c);ix=ix[np.argsort(order[ix])]
        for i,b in enumerate(np.array_split(ix,3)):fold[b]=i
    study=ROOT/'artifacts'/f'a-study-gain-scheme-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':digest(Path(__file__)),
      'model_source_sha256':digest(ROOT/'src/zhixun/gas_gain_scheme.py'),'data':verify_inputs('A',ROOT),'recipes':RECIPES,'scope':'authorized training source-order CV; final public reused development panel',
      'comparison':'fixed e3ac Sampler; deployed gain04/share085/Tol1 baseline versus paired or grouped gain candidates; grouping is a synthetic proxy, not verified sensor layout',
      'adoption_conditions':'train-CV clean F1/accuracy and worst stress nondecreasing; independent stress confirmation; public F1 strictly improves and accuracy/worst source-stage nondecreasing; no class recall collapses',
      'limitations':'source order and sensor-gain stress are proxies; no extra real batch available; no hidden fit rows','new_annotations':0,'public_fit_rows':0,
      'selection':'freeze top two train-only recipes before public; retain parent when all gates fail'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def cv(folder,rec):
        names=('published',*RECIPES);kinds=('clean','gain-low','gain-high','gain-offset');pred={s:{n:np.zeros((len(tr.y),6)) for n in names} for s in kinds};confirm={n:np.zeros((len(tr.y),6)) for n in names};evidence=[];costs={n:0. for n in RECIPES}
        for i in range(3):
            mask=fold==i;fit,held=subset(tr,~mask),subset(tr,mask);base=cold_parent('A',official,fit);base=fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0]
            models={'published':base}
            for n,r in RECIPES.items():
                st=time.process_time();models[n]=fit_gain_scheme(base,fit.x,fit.y,**r)[0];costs[n]+=time.process_time()-st
            rng=np.random.default_rng(8020+i);scale=np.maximum(np.median(np.abs(fit.x),axis=0),1e-8)
            xs=(held.x,held.x*np.exp(rng.normal(0,.04,128)),held.x*np.exp(rng.normal(0,.12,128)),held.x*np.exp(rng.normal(0,.12,128))+scale*rng.normal(0,.03,128))
            unseen=held.x*np.exp(np.random.default_rng(19001+i).normal(0,.12,128))
            for s,x in zip(kinds,xs):
                for n,m in models.items():pred[s][n][mask]=m.predict(x)
            for n,m in models.items():confirm[n][mask]=m.predict(unseen)
            evidence.append({'fold':i,'fit_ids_sha256':hashlib.sha256(json.dumps(fit.ids).encode()).hexdigest(),'held_ids':held.ids});print('CV_FOLD',i+1,flush=True)
        metrics={s:{n:classification_metrics(p,tr.y,official.meta['classes'])[0] for n,p in v.items()} for s,v in pred.items()};gates={};scores={}
        for n in RECIPES:
            a,b=metrics['clean']['published'],metrics['clean'][n];old=[metrics[s]['published']['macro_f1'] for s in kinds];new=[metrics[s][n]['macro_f1'] for s in kinds]
            ck={'clean_accuracy':b['accuracy']>=a['accuracy']-1e-12,'clean_F1':b['macro_f1']>=a['macro_f1']-1e-12,'worst_stress':min(new)>=min(old)-1e-12,'mean_stress':np.mean(new)>=np.mean(old)-1e-12}
            gates[n]={'pass':all(ck.values()),'checks':{k:bool(v) for k,v in ck.items()}};scores[n]=.4*b['accuracy']+.3*b['macro_f1']+.3*min(new)
        ranking=sorted(RECIPES,key=lambda n:(not gates[n]['pass'],-scores[n]));frozen=ranking[:2];write_json(folder/'frozen_before_confirmation.json',frozen)
        confirmation={n:classification_metrics(p,tr.y,official.meta['classes'])[0] for n,p in confirm.items()}
        for n in frozen:
            gates[n]['checks']['independent_gain_accuracy']=confirmation[n]['accuracy']>=confirmation['published']['accuracy']-1e-12
            gates[n]['checks']['independent_gain_F1']=confirmation[n]['macro_f1']>=confirmation['published']['macro_f1']-1e-12
            gates[n]['pass']=all(gates[n]['checks'].values())
        for i,(s,v) in enumerate(metrics.items()):rec.log(i,scalar_points(v,s))
        rec.log(10,scalar_points(confirmation,'confirmation'));rec.log(11,scalar_points(costs,'fit_cpu'))
        np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,fold=fold,**{s+'__'+n:p for s,v in pred.items() for n,p in v.items()})
        print('RANK',[(n,gates[n]['pass'],scores[n]) for n in ranking],flush=True)
        return {'metrics':metrics,'confirmation':confirmation,'gates':gates,'ranking':ranking,'frozen':frozen,'partitions':evidence,'fit_cpu':costs}
    selected=record(study,'A-gain-scheme-train-CV',config,cv);write_json(study/'frozen_recipes.json',selected['frozen'])
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));tg,vg=metadata('A','train'),metadata('A','validation');vs=stages('A',rows('A','validation'))
    for n in selected['frozen']:
        def public(folder,rec,n=n):
            parent=load_model(ROOT/cfg['selected_checkpoints']['A']);before=measured('A',parent,va,vg,vs);m,fit=fit_gain_scheme(parent,tr.x,tr.y,**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz');np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));after=measured('A',m,va,vg,vs)
            ck={'F1_strict':after['overall']['macro_f1']>before['overall']['macro_f1'],'accuracy':after['overall']['accuracy']>=before['overall']['accuracy'],'worst_source_stage':after['stage_summary']['worst_main']>=before['stage_summary']['worst_main']-1e-12,'train_CV_and_confirm':selected['gates'][n]['pass']}
            for c in official.meta['classes']:
                if before['classes'][c]['recall']>0:ck['recall_positive_'+c]=after['classes'][c]['recall']>0
            adopted=all(ck.values());rec.log(0,scalar_points(before,'published'));rec.log(1,{**scalar_points(after,'candidate'),'decision/adopted':int(adopted)})
            print('PUBLIC',n,after['overall'],'PASS',adopted,ck,flush=True)
            return {'reference':before,'candidate':after,'gate':{'pass':adopted,'checks':ck},'fit':fit,'selected':'candidate' if adopted else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'A-'+n,{**config,'recipe':n,'parameters':RECIPES[n]},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
