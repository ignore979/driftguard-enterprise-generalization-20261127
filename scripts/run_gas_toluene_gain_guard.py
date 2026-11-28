"""Freeze Toluene evidence gates on cached actual OOF predictions before public."""
from pathlib import Path
from datetime import datetime,UTC
import os,sys,json,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import measured,rows,stages
from run_takeover_study import record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.metrics import classification_metrics
from zhixun.gas_toluene_gain_guard import guarded_scores,fit_toluene_gain_guard,enable_toluene_gain_guard
RECIPES={f'm{m:g}-c{c:g}':{'margin':m,'parent_cap':c} for m in (0.,.5,1.) for c in (1.,2.,5.)}
SOURCE=ROOT/'artifacts/a-study-gain-anchor-20261128T105502/A-gain-anchor-train-CV'
def main():
 official=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,'A') for s in ('train','validation')];verify_split(tr,va);t=official.meta['classes'].index('Toluene')
 study=ROOT/'artifacts'/f'a-study-toluene-gain-guard-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
 cfg={'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/gas_toluene_gain_guard.py'),
 'data':verify_inputs('A',ROOT),'recipes':RECIPES,'comparison':'fixed e3ac Sampler; calibrated baseline vs changing only uncertain Toluene calls','source_oof_sha256':digest(SOURCE/'oof_stress_predictions.npz'),
 'scope':'cached actual train OOF model predictions; same train source-order folds/stress bank reused for development; freeze two before public',
 'limitation':'stress bank reused after earlier anchored-mixture analysis; not a new blind holdout or real unseen batch proof',
 'adoption_conditions':'clean, mean and worst stress accuracy/F1 nondecreasing in both banks; public strict F1 improvement, accuracy/worst source stage nondecrease; no class collapse',
 'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'artifact_policy':'retain parent on any failed gate; experimental recipes stored separately'}
 write_json(study/'registration.json',cfg);print('STUDY',study,flush=True)
 def cv(folder,rec):
  with np.load(SOURCE/'oof_stress_predictions.npz',allow_pickle=False) as z:
   y=z['y'];np.testing.assert_array_equal(y,tr.y);pairs={s:z[s] for s in ('selection','confirmation')}
  stats={};switches={};gates={};scores={}
  for phase,(a,b) in pairs.items():
   stats[phase]={'published':[classification_metrics(p,y,official.meta['classes'])[0] for p in a]};switches[phase]={}
   for n,r in RECIPES.items():
    values=[guarded_scores(old,new,t,**r) for old,new in zip(a,b)];stats[phase][n]=[classification_metrics(p,y,official.meta['classes'])[0] for p,m in values];switches[phase][n]=[int(m.sum()) for p,m in values]
  def check(a,b):
   out={}
   for k in ('accuracy','macro_f1'):
    out['clean_'+k]=b[0][k]>=a[0][k]-1e-12;out['mean_'+k]=np.mean([m[k] for m in b[1:]])>=np.mean([m[k] for m in a[1:]])-1e-12;out['worst_'+k]=min(m[k] for m in b[1:])>=min(m[k] for m in a[1:])-1e-12
   return {k:bool(v) for k,v in out.items()}
  for n in RECIPES:
   ck=check(stats['selection']['published'],stats['selection'][n]);gates[n]={'pass':all(ck.values()),'checks':ck};m=stats['selection'][n];scores[n]=np.mean([v['macro_f1']+v['accuracy'] for v in m])+min(v['macro_f1'] for v in m)
  ranking=sorted(RECIPES,key=lambda n:(not gates[n]['pass'],-scores[n],RECIPES[n]['parent_cap'],-RECIPES[n]['margin']));frozen=ranking[:2];write_json(folder/'frozen_before_confirmation.json',frozen)
  for n in frozen:
   ck=check(stats['confirmation']['published'],stats['confirmation'][n]);gates[n]['checks'].update({'confirm_'+k:v for k,v in ck.items()});gates[n]['pass']=all(gates[n]['checks'].values())
  for i,(phase,d) in enumerate(stats.items()):
   for j,(n,ms) in enumerate(d.items()):rec.log(i*20+j,{f'{phase}/{n}/mean_F1':float(np.mean([m['macro_f1'] for m in ms])),f'{phase}/{n}/worst_F1':min(m['macro_f1'] for m in ms),f'{phase}/{n}/mean_accuracy':float(np.mean([m['accuracy'] for m in ms]))})
  print('RANK',[(n,gates[n]['pass']) for n in ranking],flush=True)
  return {'metrics':stats,'gates':gates,'switch_counts':switches,'ranking':ranking,'frozen':frozen}
 selected=record(study,'A-toluene-gain-guard-train-CV',cfg,cv);write_json(study/'frozen_recipes.json',selected['frozen']);vg=metadata('A','validation');vs=stages('A',rows('A','validation'));deployed=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
 for n in selected['frozen']:
  def public(folder,rec,n=n):
   parent=load_model(ROOT/deployed['selected_checkpoints']['A']);before=measured('A',parent,va,vg,vs);m,info=fit_toluene_gain_guard(parent,tr.x,tr.y,**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=enable_toluene_gain_guard(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));after=measured('A',restored,va,vg,vs)
   base=parent.predict(va.x);out=m.predict(va.x);mask=base.argmax(axis=1)!=t;np.testing.assert_array_equal(base[mask],out[mask])
   ck={'F1_strict':after['overall']['macro_f1']>before['overall']['macro_f1'],'accuracy':after['overall']['accuracy']>=before['overall']['accuracy'],'worst_source_stage':after['stage_summary']['worst_main']>=before['stage_summary']['worst_main']-1e-12,'training_stress':selected['gates'][n]['pass']}
   for c in official.meta['classes']:
    if before['classes'][c]['recall']>0:ck['recall_positive_'+c]=after['classes'][c]['recall']>0
   adopt=all(ck.values());rec.log(0,scalar_points(before,'published'));rec.log(1,{**scalar_points(after,'candidate'),'decision/adopted':int(adopt)})
   print('PUBLIC',n,after['overall'],'PASS',adopt,ck,flush=True)
   return {'reference':before,'candidate':after,'gate':{'pass':adopt,'checks':ck},'fit':info,'selected':'candidate' if adopt else 'parent','non_toluene_rows_exact':True,'checkpoint_sha256':digest(folder/'checkpoint.npz')}
  record(study,'A-'+n,{**cfg,'parameters':RECIPES[n],'recipe':n},public)
 print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
