"""Freeze a conservative grouped-gain interpolation on train-side stress folds."""
from pathlib import Path
from datetime import datetime,UTC
import json,hashlib,os,sys,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import cold_parent,subset,rows,stages,measured
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.gas_gain_scheme import fit_gain_scheme
from zhixun.gas_gain_anchor import fit_gain_anchor,enable_gain_anchor
from zhixun.metrics import classification_metrics
ALPHAS=(.1,.25,.5,.75)
def metrics(p,y,classes):return classification_metrics(p,y,classes)[0]
def geometric(a,b,alpha):
 z=(1-alpha)*np.log(np.maximum(a,1e-300))+alpha*np.log(np.maximum(b,1e-300));z-=z.max(axis=1,keepdims=True);p=np.exp(z);return p/p.sum(axis=1,keepdims=True)
def main():
 official=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,'A') for s in ('train','validation')];verify_split(tr,va)
 order=np.array([r['meta']['source_index'] for r in rows('A','train')]);fold=np.zeros(len(tr.y),int)
 for c in range(6):
  ix=np.flatnonzero(tr.y==c);ix=ix[np.argsort(order[ix])]
  for i,b in enumerate(np.array_split(ix,4)):fold[b]=i
 study=ROOT/'artifacts'/f'a-study-gain-anchor-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
 cfg={'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':digest(Path(__file__)),
 'model_source_sha256':digest(ROOT/'src/zhixun/gas_gain_anchor.py'),'data':verify_inputs('A',ROOT),'alphas':ALPHAS,
 'comparison':'unchanged e3ac Sampler; calibrated baseline vs 10/25/50/75 percent grouped-gain logit interpolation',
 'scope':'4 class-stratified source-order train folds with fresh synthetic stress seeds; reused fixed public development panel',
 'limitations':'all original training rows used in earlier development; fresh perturbations and splits are not new real devices/batches',
 'adoption_conditions':'clean accuracy/F1, mean and worst of 20 stress-seed F1/accuracy nondecreasing; same gates on 20 independent confirmation seeds; public F1 strictly higher, accuracy/worst source-stage nondecreasing, no class collapse',
 'selection':'freeze two on training-CV before confirmation and public; reject whenever any gate fails','new_annotations':0,'hidden_fit_rows':0,'public_fit_rows':0}
 write_json(study/'registration.json',cfg);print('STUDY',study,flush=True)
 def cv(folder,rec):
  pairs={phase:np.zeros((2,21,len(tr.y),6)) for phase in ('selection','confirmation')};evidence=[]
  for f in range(4):
   mask=fold==f;fit,held=subset(tr,~mask),subset(tr,mask);base=cold_parent('A',official,fit);base=fit_gas_calibration(base,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0];new=fit_gain_scheme(base,fit.x,fit.y,noise=.02,group_size=16,symmetric=True,share=.85)[0];scale=np.maximum(np.median(np.abs(fit.x),axis=0),1e-8)
   for phase,seed in [('selection',45107),('confirmation',79231)]:
    for j in range(21):
     if j==0:x=held.x
     else:
      rng=np.random.default_rng(seed+f*100+j);noise=.04 if j%3==0 else .12;x=held.x*np.exp(rng.normal(0,noise,128))
      if j%4==0:x=x+scale*rng.normal(0,.03,128)
     pairs[phase][0,j,mask]=base.predict(x);pairs[phase][1,j,mask]=new.predict(x)
   evidence.append({'fold':f,'held_ids':held.ids,'fit_ids_sha256':hashlib.sha256(json.dumps(fit.ids).encode()).hexdigest()});print('FOLD',f+1,flush=True)
  stats={};gates={}
  for phase,(a,b) in pairs.items():
   stats[phase]={'published':[metrics(p,tr.y,official.meta['classes']) for p in a]}
   for alpha in ALPHAS:stats[phase][str(alpha)]=[metrics(geometric(x,y,alpha),tr.y,official.meta['classes']) for x,y in zip(a,b)]
  def check(old,new):
   out={}
   for k in ('accuracy','macro_f1'):
    out['clean_'+k]=new[0][k]>=old[0][k]-1e-12
    out['mean_'+k]=np.mean([m[k] for m in new[1:]])>=np.mean([m[k] for m in old[1:]])-1e-12
    out['worst_'+k]=min(m[k] for m in new[1:])>=min(m[k] for m in old[1:])-1e-12
   return {k:bool(v) for k,v in out.items()}
  scores={}
  for alpha in ALPHAS:
   n=str(alpha);checks=check(stats['selection']['published'],stats['selection'][n]);gates[n]={'pass':all(checks.values()),'checks':checks};ms=stats['selection'][n];scores[n]=np.mean([m['macro_f1']+m['accuracy'] for m in ms])+min(m['macro_f1'] for m in ms)
  ranking=sorted(map(str,ALPHAS),key=lambda n:(not gates[n]['pass'],-scores[n],float(n)));frozen=ranking[:2];write_json(folder/'frozen_before_confirmation.json',frozen)
  for n in frozen:
   checks=check(stats['confirmation']['published'],stats['confirmation'][n]);gates[n]['checks'].update({'confirm_'+k:v for k,v in checks.items()});gates[n]['pass']=all(gates[n]['checks'].values())
  for i,(phase,v) in enumerate(stats.items()):
   for j,(n,ms) in enumerate(v.items()):rec.log(i*10+j,{f'{phase}/{n}/mean_F1':float(np.mean([m['macro_f1'] for m in ms])),f'{phase}/{n}/worst_F1':min(m['macro_f1'] for m in ms),f'{phase}/{n}/mean_accuracy':float(np.mean([m['accuracy'] for m in ms]))})
  print('RANK',[(n,gates[n]['pass'],gates[n]['checks']) for n in ranking],flush=True)
  np.savez_compressed(folder/'oof_stress_predictions.npz',fold=fold,y=tr.y,**pairs)
  return {'stats':stats,'gates':gates,'ranking':ranking,'frozen':frozen,'partitions':evidence}
 selected=record(study,'A-gain-anchor-train-CV',cfg,cv);write_json(study/'frozen_recipes.json',selected['frozen']);vg=metadata('A','validation');vs=stages('A',rows('A','validation'));deployed=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
 for n in selected['frozen']:
  def public(folder,rec,n=n):
   parent=load_model(ROOT/deployed['selected_checkpoints']['A']);before=measured('A',parent,va,vg,vs);m,info=fit_gain_anchor(parent,tr.x,tr.y,alpha=float(n));m.save(folder/'checkpoint.npz');restored=enable_gain_anchor(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));after=measured('A',restored,va,vg,vs)
   checks={'F1_strict':after['overall']['macro_f1']>before['overall']['macro_f1'],'accuracy':after['overall']['accuracy']>=before['overall']['accuracy'],'worst_source_stage':after['stage_summary']['worst_main']>=before['stage_summary']['worst_main']-1e-12,'training_stress_and_confirmation':selected['gates'][n]['pass']}
   for c in official.meta['classes']:
    if before['classes'][c]['recall']>0:checks['recall_positive_'+c]=after['classes'][c]['recall']>0
   adopted=all(checks.values());rec.log(0,scalar_points(before,'parent'));rec.log(1,{**scalar_points(after,'candidate'),'decision/adopted':int(adopted)})
   print('PUBLIC',n,after['overall'],'PASS',adopted,checks,flush=True)
   return {'reference':before,'candidate':after,'gate':{'pass':adopted,'checks':checks},'fit':info,'selected':'candidate' if adopted else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
  record(study,'A-alpha-'+n,{**cfg,'alpha':float(n)},public)
 print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
