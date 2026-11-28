"""One frozen wider Acetaldehyde-to-Ethanol guard, tested on a fresh perturbation bank then public."""
from pathlib import Path
from datetime import datetime,UTC
import json,os,sys,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import cold_parent,subset,rows,stages,measured
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.metrics import classification_metrics
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.gas_gain_scheme import fit_gain_scheme
from zhixun.gas_ethanol_pair_guard import pair_scores,fit_ethanol_pair_guard,enable_ethanol_pair_guard
RECIPE={'margin':1.,'parent_cap':10.}
def main():
 official=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,'A') for s in ('train','validation')];verify_split(tr,va);t=official.meta['classes'].index('Acetaldehyde');target=official.meta['classes'].index('Ethanol')
 study=ROOT/'artifacts'/f'a-study-ethanol-pair-fixed-confirm-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
 cfg={'seed':42,'perturbation_seed':127393,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/gas_ethanol_pair_guard.py'),
 'data':verify_inputs('A',ROOT),'recipe':RECIPE,'comparison':'one fixed wider-cap Acetaldehyde-to-Ethanol guard vs calibrated baseline; e3ac Sampler fixed',
 'scope':'fresh stress seed bank on original train source folds, then one reused public development evaluation',
 'selection_note':'one frozen one-way Ethanol/Acetaldehyde correction matching the user diagnostic target; no parameter tuning in this study',
 'limitations':'same original training rows; synthetic gain is not unseen real device/batch proof; prior public observations informed this follow-up design',
 'adoption_conditions':'fresh-bank clean/mean/worst accuracy/F1 nondecreasing; public strict F1 gain and accuracy/worst-source nondecrease; no class recall collapse',
 'new_annotations':0,'public_fit_rows':0,'hidden_fit_rows':0}
 write_json(study/'registration.json',cfg);print('STUDY',study,flush=True)
 def confirm(folder,rec):
  order=np.array([r['meta']['source_index'] for r in rows('A','train')]);fold=np.zeros(len(tr.y),int)
  for c in range(6):
   ix=np.flatnonzero(tr.y==c);ix=ix[np.argsort(order[ix])]
   for i,b in enumerate(np.array_split(ix,4)):fold[b]=i
  base=np.zeros((21,len(tr.y),6));candidate=base.copy();changed=np.zeros(21,int)
  for f in range(4):
   mask=fold==f;fit,held=subset(tr,~mask),subset(tr,mask);a=cold_parent('A',official,fit);a=fit_gas_calibration(a,fit.x,fit.y,noise=.04,share=.85,toluene_penalty=1.)[0];b=fit_gain_scheme(a,fit.x,fit.y,noise=.02,group_size=16,symmetric=True,share=.85)[0];scale=np.maximum(np.median(np.abs(fit.x),axis=0),1e-8)
   for j in range(21):
    if j==0:x=held.x
    else:
     rng=np.random.default_rng(127393+100*f+j);x=held.x*np.exp(rng.normal(0,.04 if j%3==0 else .12,128))
     if j%4==0:x=x+scale*rng.normal(0,.03,128)
    p=a.predict(x);q,m=pair_scores(p,b.predict(x),t,target,**RECIPE);base[j,mask]=p;candidate[j,mask]=q;changed[j]+=int(m.sum())
   print('CONFIRM_FOLD',f+1,flush=True)
  stats={n:[classification_metrics(p,tr.y,official.meta['classes'])[0] for p in values] for n,values in [('baseline',base),('candidate',candidate)]};ck={}
  for k in ('accuracy','macro_f1'):
   a,b=stats['baseline'],stats['candidate'];ck['clean_'+k]=b[0][k]>=a[0][k]-1e-12;ck['mean_'+k]=np.mean([r[k] for r in b[1:]])>=np.mean([r[k] for r in a[1:]])-1e-12;ck['worst_'+k]=min(r[k] for r in b[1:])>=min(r[k] for r in a[1:])-1e-12
  for i,(n,v) in enumerate(stats.items()):rec.log(i,{n+'/mean_F1':float(np.mean([r['macro_f1'] for r in v])),n+'/worst_F1':min(r['macro_f1'] for r in v),n+'/mean_accuracy':float(np.mean([r['accuracy'] for r in v]))})
  np.savez_compressed(folder/'oof_predictions.npz',base=base,candidate=candidate,y=tr.y,fold=fold)
  ck={k:bool(v) for k,v in ck.items()};print('CONFIRM_GATE',ck,flush=True)
  return {'metrics':stats,'gate':{'pass':all(ck.values()),'checks':ck},'changed_predictions':changed.tolist()}
 confirmation=record(study,'A-fixed-guard-fresh-stress',cfg,confirm)
 def public(folder,rec):
  deployed=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));parent=load_model(ROOT/deployed['selected_checkpoints']['A']);vg=metadata('A','validation');vs=stages('A',rows('A','validation'));before=measured('A',parent,va,vg,vs);m,fit=fit_ethanol_pair_guard(parent,tr.x,tr.y,**RECIPE);m.save(folder/'checkpoint.npz');restored=enable_ethanol_pair_guard(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));after=measured('A',restored,va,vg,vs)
  ck={'F1_strict':after['overall']['macro_f1']>before['overall']['macro_f1'],'accuracy':after['overall']['accuracy']>=before['overall']['accuracy'],'worst_source':after['stage_summary']['worst_main']>=before['stage_summary']['worst_main']-1e-12,'fresh_train_stress':confirmation['gate']['pass']}
  for c in official.meta['classes']:
   if before['classes'][c]['recall']>0:ck['recall_positive_'+c]=after['classes'][c]['recall']>0
  adopt=all(ck.values());rec.log(0,scalar_points(before,'baseline'));rec.log(1,{**scalar_points(after,'candidate'),'decision/adopted':int(adopt)})
  print('PUBLIC',after['overall'],'PASS',adopt,ck,flush=True)
  return {'reference':before,'candidate':after,'gate':{'pass':adopt,'checks':ck},'fit':fit,'selected':'candidate' if adopt else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
 record(study,'A-fixed-guard-public',cfg,public);print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
