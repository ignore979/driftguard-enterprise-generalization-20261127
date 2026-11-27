"""Paired original/new A trajectory ablation on changing authorized public slices.

No public labels are fitted. This is a diagnostic validation reuse experiment,
not an unseen-batch or hidden-score estimate, and no candidate is deployed.
"""
from pathlib import Path
from datetime import UTC,datetime
from unittest.mock import patch
import copy,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
from zhixun.contest_next_runtime import load_model,measurements,decision
from zhixun.a_next_round import train_candidate
from zhixun.stage_calibration import fit_gas_calibration
from run_takeover_study import record,scalar_points
from run_phase2_models import rows,subset
ARMS={'original':None,
      'published':{'noise':.04,'share':.85,'toluene_penalty':1.},
      'calibration_without_extra_gate':{'noise':.04,'share':.85,'toluene_penalty':1.},
      'clean_mix_without_bias':{'noise':0.,'share':.85,'toluene_penalty':0.}}
def main():
    initial=load_model(ROOT/'data/A/checkpoint.npz')
    tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',initial,'A') for s in ('train','validation')];verify_split(tr,va)
    source=np.array([r['meta']['source_index'] for r in rows('A','validation')])
    panels=[]
    for index in range(1,11):
        mask=np.zeros(len(va.y),bool)
        for label in range(6):
            ix=np.flatnonzero(va.y==label);ix=ix[np.argsort(source[ix])]
            # Prefixes expose increasingly late source-order rows while retaining
            # all six classes. The very small Toluene support remains explicit.
            count=max(1,int(np.ceil(len(ix)*(.35+.65*index/10))))
            mask[ix[:count]]=True
        panels.append(subset(va,mask))
    study=ROOT/'artifacts'/f'a-study-moving-panel-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'A','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'script_sha256':digest(Path(__file__)),'data':verify_inputs('A',ROOT),'arms':ARMS,
      'comparison':'same official checkpoint and train445, same ten changing source-order public prefixes; isolate calibration versus extra gate',
      'scope':'diagnostic_authorized_public_slice_replay_not_platform_reproduction',
      'sampler_control':'fixed deterministic gate-following fixture, no LLM tokens, no Sampler retraining',
      'adoption_conditions':'existing same-panel macro-F1/accuracy/class-collapse gates; add extra class gate only for published arm; diagnostic only, no deployment',
      'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'public_panels_reused_for_model_selection':True,
      'limitation':'one fixed training batch; no platform round training data; slices overlap; final panel not an independent test'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    results={}
    for name,settings in ARMS.items():
        def replay(folder,rec,name=name,settings=settings):
            parent=copy.deepcopy(initial);history=[];selected=[]
            with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1' if name=='published' else '0'}):
                for index,panel in enumerate(panels,1):
                    cpu=time.process_time();before,bd=measurements('A',parent,panel)
                    model,losses,info=train_candidate(parent,tr,index,time.monotonic()+180)
                    if settings is not None:model,info['calibration']=fit_gas_calibration(model,tr.x,tr.y,**settings)
                    after,ad=measurements('A',model,panel)
                    eligible,violations=decision('A',bd,before,after,bd,ad)
                    if eligible:
                        parent=model;selected.append(index);parent.save(folder/f'selected-r{index:02d}.npz')
                    current=after if eligible else before
                    row={'round':index,'before':before,'after':after,'selected':current,'adopted':eligible,
                      'violations':violations,'before_classes':bd,'candidate_classes':ad,'method':info,
                      'panel_rows':len(panel.y),'panel_ids_sha256':hashlib.sha256(json.dumps(panel.ids).encode()).hexdigest(),
                      'cpu_seconds':time.process_time()-cpu}
                    history.append(row);rec.log(index,{**scalar_points(current,'selected'),**scalar_points(after,'candidate'),
                       'decision/adopted':int(eligible),'resources/cpu_seconds':row['cpu_seconds'],'panel/rows':len(panel.y)})
                    write_json(folder/'progress.json',{'rounds':history,'selected_rounds':selected})
                    print('ROUND',name,index,'parent',round(before['macro_f1'],6),'candidate',round(after['macro_f1'],6),'adopt',eligible,'why',violations,flush=True)
                final,detail=measurements('A',parent,va);parent.save(folder/'checkpoint.npz')
            rec.log(20,scalar_points(final,'full_public_final'))
            return {'rounds':history,'selected_rounds':selected,'final_public':final,'final_public_classes':detail,
              'checkpoint_sha256':digest(folder/'checkpoint.npz'),'industrial_adoption':'diagnostic_only_not_released',
              'total_fit_cpu_seconds':sum(r['cpu_seconds'] for r in history)}
        results[name]=record(study,'A-moving-'+name,{**config,'arm':name,'parameters':settings},replay)
    write_json(study/'paired_results.json',results)
    print('SUMMARY',{n:{'selected':r['selected_rounds'],'final':r['final_public'],'cpu':r['total_fit_cpu_seconds']} for n,r in results.items()},flush=True)
if __name__=='__main__':main()
