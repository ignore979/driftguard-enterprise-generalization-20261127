"""Nested train source-block selection, frozen outer/stress confirmation, fixed public."""
from pathlib import Path
from datetime import UTC,datetime
import os,sys,json,subprocess,hashlib,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import cold_parent,subset,rows,stages,measured
from run_takeover_study import record,metadata,scalar_points
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.gas_gain_scheme import fit_gain_scheme
from zhixun.gas_confidence_router import fit_router,enable_router
from zhixun.metrics import classification_metrics
RECIPES={f'router-margin{m}-adv{a}':dict(maximum_parent_margin=m,confidence_advantage=a) for m in (.2,.5,.8) for a in (0.,.1)}
def calc(p,y,classes):return classification_metrics(p,y,classes)[0]
def bank(models,x,scale,y,classes,seed):
    result={n:[] for n in models}
    for j in range(17):
        a=x
        if j:
            rng=np.random.default_rng(seed+j);a=x*np.exp(rng.normal(0,.04 if j%3==0 else .12,128))
            if j%4==0:a=a+scale*rng.normal(0,.03,128)
        for n,m in models.items():result[n].append(m.predict(a))
    return result
def metric_bank(pred,y,classes):return {n:[calc(p,y,classes) for p in ps] for n,ps in pred.items()}
def check(a,b):
    c={}
    for k in ('accuracy','macro_f1'):
        c['clean_'+k]=b[0][k]>=a[0][k]-1e-12
        c['mean_'+k]=float(np.mean([m[k] for m in b[1:]]))>=float(np.mean([m[k] for m in a[1:]]))-1e-12
        c['worst_'+k]=min(m[k] for m in b[1:])>=min(m[k] for m in a[1:])-1e-12
    return {k:bool(v) for k,v in c.items()}
def main():
    initial=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',initial,'A') for s in ('train','validation')];verify_split(tr,va)
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    order=np.array([r['meta']['source_index'] for r in rows('A','train')]);outer=np.zeros(len(tr.y),bool);fold=np.full(len(tr.y),-1)
    for c in range(6):
        ix=np.flatnonzero(tr.y==c);ix=ix[np.argsort(order[ix])];b=max(3,int(.8*len(ix)));outer[ix[b:]]=True
        for i,part in enumerate(np.array_split(ix[:b],3)):fold[part]=i
    study=ROOT/'artifacts'/f'a-study-router-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'A','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/gas_confidence_router.py'),'data':verify_inputs('A',ROOT),'recipes':RECIPES,
      'comparison':'confirmed G4 versus G16 ablation and train-only confidence-gated tangent alternative; fixed existing Sampler','sampler_control':cfg['sampler_checkpoint_path'],
      'selection':'inner 3 class/source blocks on first80percent/class; freeze top2 before last20percent/class outer and independent stress bank; then unchanged public',
      'adoption_conditions':'clean/mean/worst accuracy and F1 nonregression on inner, outer, independent stress; public F1 strictly improves and accuracy/worst-source nondecrease, no recall collapse',
      'limitations':'reused development training/public panels; reused outer/inner source split; fresh gain seeds are proxies, not new real batches; no hidden fit',
      'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def cv(folder,rec):
        names=('reference','G16',*RECIPES);pred={n:np.zeros((17,len(tr.y),6)) for n in names};evidence=[];costs={n:0. for n in RECIPES}
        for i in range(3):
            mask=fold==i;fit=subset(tr,(fold>=0)&~mask);held=subset(tr,mask)
            base=cold_parent('A',initial,fit);base=fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0]
            models={'reference':base,'G16':fit_gain_scheme(base,fit.x,fit.y,noise=.02,group_size=16)[0]}
            for n,r in RECIPES.items():
                start=time.process_time();models[n]=fit_router(base,fit.x,fit.y,**r)[0];costs[n]+=time.process_time()-start
            b=bank(models,held.x,np.maximum(np.median(abs(fit.x),axis=0),1e-8),held.y,initial.meta['classes'],263123+i*100)
            for n in names:pred[n][:,mask]=np.asarray(b[n])
            evidence.append({'fold':i,'fit_ids_sha256':hashlib.sha256(json.dumps(fit.ids).encode()).hexdigest(),'held_ids':held.ids});print('INNER',i,flush=True)
        inner=metric_bank({n:p[:,~outer] for n,p in pred.items()},tr.y[~outer],initial.meta['classes'])
        gates={n:check(inner['reference'],inner[n]) for n in RECIPES}
        scores={n:float(np.mean([m['accuracy']+m['macro_f1'] for m in inner[n]]))+min(m['macro_f1'] for m in inner[n]) for n in RECIPES}
        ranking=sorted(RECIPES,key=lambda n:(not all(gates[n].values()),-scores[n]));frozen=ranking[:2]
        write_json(folder/'frozen_before_outer.json',{'recipes':frozen,'gates':gates,'ranking':ranking})
        fit,held=subset(tr,~outer),subset(tr,outer);base=cold_parent('A',initial,fit);base=fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0]
        models={'reference':base,'G16':fit_gain_scheme(base,fit.x,fit.y,noise=.02,group_size=16)[0]}
        for n in frozen:models[n]=fit_router(base,fit.x,fit.y,**RECIPES[n])[0]
        confirms={}
        for label,seed in [('outer',295107),('confirmation',318729)]:
            confirms[label]=metric_bank(bank(models,held.x,np.maximum(np.median(abs(fit.x),axis=0),1e-8),held.y,initial.meta['classes'],seed),held.y,initial.meta['classes'])
            for n in frozen:gates[n].update({label+'_'+k:v for k,v in check(confirms[label]['reference'],confirms[label][n]).items()})
        for i,(n,ms) in enumerate(inner.items()):rec.log(i,{**scalar_points(ms[0],n+'/clean'),n+'/mean_F1':float(np.mean([m['macro_f1'] for m in ms])),n+'/worst_F1':min(m['macro_f1'] for m in ms)})
        rec.log(20,scalar_points(confirms,'held'));rec.log(21,scalar_points(costs,'fit_cpu'))
        np.savez_compressed(folder/'inner_predictions.npz',y=tr.y,outer=outer,fold=fold,**pred)
        for n in frozen:print('FROZEN',n,all(gates[n].values()),flush=True)
        return {'inner':inner,'confirmation':confirms,'gates':{n:{'pass':all(v.values()),'checks':v} for n,v in gates.items()},'frozen':frozen,'partitions':evidence,'outer_ids':held.ids,'fit_cpu':costs}
    selected=record(study,'A-router-nested-training-CV',config,cv);write_json(study/'frozen_recipes.json',selected['frozen'])
    vg=metadata('A','validation');vs=stages('A',rows('A','validation'))
    for n in selected['frozen']:
        def public(folder,rec,n=n):
            parent=load_model(ROOT/cfg['selected_checkpoints']['A']);before=measured('A',parent,va,vg,vs)
            m,info=fit_router(parent,tr.x,tr.y,**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=enable_router(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x))
            after=measured('A',restored,va,vg,vs)
            checks={'F1_strict':after['overall']['macro_f1']>before['overall']['macro_f1'],'accuracy':after['overall']['accuracy']>=before['overall']['accuracy'],'worst_source':after['stage_summary']['worst_main']>=before['stage_summary']['worst_main']-1e-12,'nested_CV_and_confirmation':selected['gates'][n]['pass']}
            for c in initial.meta['classes']:
                if before['classes'][c]['recall']>0:checks['recall_positive_'+c]=after['classes'][c]['recall']>0
            adopted=all(checks.values());rec.log(0,scalar_points(before,'reference'));rec.log(1,{**scalar_points(after,'candidate'),'decision/adopted':int(adopted)})
            print('PUBLIC',n,after['overall'],'PASS',adopted,checks,flush=True)
            return {'reference':before,'candidate':after,'gate':{'pass':adopted,'checks':checks},'fit':info,'selected':'candidate' if adopted else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'A-'+n,{**config,'recipe':n,'parameters':RECIPES[n]},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
