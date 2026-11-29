"""Train-only sequential source blocks test forgetting with a fixed native trajectory."""
from pathlib import Path
from datetime import UTC,datetime
import os,sys,json,subprocess,copy,hashlib,time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_takeover_study import record,metadata,scalar_points
from zhixun.vendor.model import Model
from zhixun.contest_next_runtime import load_model
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.gas_replay_memory import fit_memory,KEY
from zhixun.data import load_dataset,verify_split,verify_inputs,digest,write_json
from zhixun.metrics import classification_metrics
SIZES=(8,32,64)
def main():
    official=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,'A') for s in ('train','validation')];verify_split(tr,va)
    order=np.array([r['meta']['source_index'] for r in rows('A','train')]);fold=np.zeros(len(tr.y),int)
    for c in range(6):
        ix=np.flatnonzero(tr.y==c);ix=ix[np.argsort(order[ix])]
        for j,part in enumerate(np.array_split(ix,5)):fold[part]=j
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));study=ROOT/'artifacts'/f'a-study-replay-memory-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'A','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/gas_replay_memory.py'),'data':verify_inputs('A',ROOT),'per_class_sizes':SIZES,
      'comparison':'shared native Adam trajectory; each round current-block-only G4 head versus same G4 head with bounded past training coresets; fixed existing Sampler','sampler_control':cfg['sampler_checkpoint_path'],
      'selection':'forward and reverse train source-order streams; first four blocks arrive sequentially; fifth block never fits a model; freeze best memory size on training-side final/worst metrics before full-original-train public',
      'adoption_conditions':'train streaming final and worst-round accuracy/F1 nondecrease in both source directions; fixed public F1 strictly improves with accuracy/worst source nondecrease; no hidden gain claimed',
      'limitations':'single real batch; artificial arrivals and reused training holdout are forgetting proxies, not official temporal stages; full-training one-shot expected equivalent at round1',
      'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'inference_cost':'same single calibrated linear head; memory is training-only'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def replay(folder,rec):
        all_stats={};gates={str(n):[] for n in SIZES};scores={str(n):[] for n in SIZES};classes=official.meta['classes']
        for direction,sequence in [('forward',(0,1,2,3,4)),('reverse',(4,3,2,1,0))]:
            held=subset(tr,fold==sequence[-1]);first=subset(tr,fold==sequence[0]);native=Model('classification',official.meta['paths'],classes,first.x,first.y,hidden=official.meta['hidden'],seed=42,learning_rate=.003,batch_size=128);native.meta['profile']='A';native.fit(first.x,first.y,20)
            memories={n:None for n in SIZES};stats={n:[] for n in ('reference',*map(str,SIZES))}
            for step,f in enumerate(sequence[:-1]):
                current=subset(tr,fold==f)
                if step:native.meta['learning_rate']=.0003;native.fit(current.x,current.y,3)
                baseline=fit_gas_calibration(native,current.x,current.y,noise=.04,share=.85,toluene_penalty=1.)[0]
                stat=classification_metrics(baseline.predict(held.x),held.y,classes)[0];stats['reference'].append(stat);rec.log(step,scalar_points(stat,direction+'/reference'))
                for n in SIZES:
                    parent=copy.deepcopy(baseline)
                    if memories[n] is not None:parent.meta[KEY]=copy.deepcopy(memories[n])
                    start=time.process_time();model,info=fit_memory(parent,current.x,current.y,per_class=n);cost=time.process_time()-start;memories[n]=copy.deepcopy(model.meta[KEY]);v=classification_metrics(model.predict(held.x),held.y,classes)[0];stats[str(n)].append(v)
                    rec.log(step,{**scalar_points(v,direction+'/'+str(n)),direction+'/'+str(n)+'/fit_cpu_seconds':cost})
                    if step==3:
                        p=folder/f'{direction}_{n}.npz';model.save(p);np.testing.assert_array_equal(model.predict(held.x),load_model(p).predict(held.x))
                print('STREAM',direction,step,{n:v[-1] for n,v in stats.items()},flush=True)
            for n in map(str,SIZES):
                ck={}
                for k in ('accuracy','macro_f1'):
                    ck['final_'+k]=stats[n][-1][k]>=stats['reference'][-1][k]-1e-12;ck['worst_round_'+k]=min(v[k] for v in stats[n])>=min(v[k] for v in stats['reference'])-1e-12
                gates[n].append(all(ck.values()));scores[n].append(stats[n][-1]['macro_f1']+.5*min(v['macro_f1'] for v in stats[n]))
            all_stats[direction]={'metrics':stats,'held_ids':held.ids,'arrival_blocks':sequence[:-1]};write_json(folder/'progress.json',all_stats)
        ranking=sorted(map(str,SIZES),key=lambda n:(not all(gates[n]),-np.mean(scores[n]),int(n)));frozen=ranking[0]
        return {'streams':all_stats,'gates':{n:all(v) for n,v in gates.items()},'ranking':ranking,'frozen':frozen}
    selected=record(study,'A-memory-streaming-training-only',config,replay);n=int(selected['frozen']);write_json(study/'frozen_recipe.json',{'per_class':n})
    def public(folder,rec):
        parent=load_model(ROOT/cfg['selected_checkpoints']['A']);ref=measured('A',parent,va,metadata('A','validation'),stages('A',rows('A','validation')));m,info=fit_memory(parent,tr.x,tr.y,per_class=n);m.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz');np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));v=measured('A',m,va,metadata('A','validation'),stages('A',rows('A','validation')))
        ck={'F1_strict':v['overall']['macro_f1']>ref['overall']['macro_f1'],'accuracy':v['overall']['accuracy']>=ref['overall']['accuracy'],'worst_source':v['stage_summary']['worst_main']>=ref['stage_summary']['worst_main']-1e-12,'streaming_gate':selected['gates'][str(n)]};rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(all(ck.values()))});print('PUBLIC',v['overall'],'PASS',ck,flush=True)
        return {'reference':ref,'candidate':v,'fit':info,'gate':{'pass':all(ck.values()),'checks':ck},'selected':'candidate' if all(ck.values()) else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
    record(study,'A-memory-first-full-public',{**config,'per_class':n},public);print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
