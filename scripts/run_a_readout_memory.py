"""Readout-memory hypothesis: paired train-only synthetic streaming and untouched public check."""
from pathlib import Path
from datetime import UTC,datetime
import argparse,copy,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_takeover_study import record,scalar_points
from run_phase2_models import subset,rows
from zhixun.data import Dataset,load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.contest_next_runtime import load_model,candidate_for,decision
from zhixun.vendor.model import Model
from zhixun.a_next_round import train_candidate
from zhixun.a_gas_runtime import fit_gas_head,gas_promotion
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.a_readout_memory import merge_training,replay_candidate
from zhixun.metrics import classification_metrics
def metric(m,x,y):return classification_metrics(m.predict(x),y,m.meta['classes'])
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('clean','synthetic'),default='synthetic');parser.add_argument('--stress-seed',type=int,default=1800);parser.add_argument('--calibration',choices=('original','published'),default='original');args=parser.parse_args()
    os.environ['DRIFTGUARD_A_GAIN_CALIBRATION']='1' if args.calibration=='published' else '0'
    official=load_model(ROOT/'data/A/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',official,'A') for s in ('train','validation')];verify_split(tr,va)
    source=np.array([r['meta']['source_index'] for r in rows('A','train')]);fit=[];tune=[];confirm=[];stage=[[] for _ in range(5)]
    for label in range(6):
        ix=np.flatnonzero(tr.y==label);ix=ix[np.argsort(source[ix])];a=int(len(ix)*.6);b=int(len(ix)*.8)
        fit.extend(ix[:a]);tune.extend(ix[a:b]);confirm.extend(ix[b:])
        for i,block in enumerate(np.array_split(ix[:a],5)):stage[i].extend(block)
    def pick(indices):return subset(tr,np.isin(np.arange(len(tr.y)),indices))
    tune,confirm=pick(tune),pick(confirm)
    gains=[np.ones(128) if args.mode=='clean' else np.exp(np.random.default_rng(args.stress_seed+i).normal(0,.12,128)) for i in range(5)]
    chunks=[]
    for i,ix in enumerate(stage):
        d=pick(ix);chunks.append(Dataset(d.ids,d.x*gains[i],d.y,d.groups))
    first=chunks[0];initial=Model('classification',official.meta['paths'],official.meta['classes'],first.x,first.y,hidden=official.meta['hidden'],seed=42,learning_rate=.003,batch_size=official.meta['batch_size'])
    initial.meta['profile']='A';initial.fit(first.x,first.y,20);initial=fit_gas_head(initial,first.x,first.y)[0]
    if args.calibration=='published':initial=fit_gas_calibration(initial,first.x,first.y,noise=.04,share=.85,toluene_penalty=1.)[0]
    study=ROOT/'artifacts'/f'a-study-readout-memory-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'A','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/a_readout_memory.py'),'data':verify_inputs('A',ROOT),
      'comparison':'same native current-projection Adam; current-only original shape readout versus bounded historical train-row shape readout',
      'scope':('real authorized rows without augmentation' if args.mode=='clean' else 'synthetic sensor gain views')+'; train-only class/source-order 60/20/20 and full-projection public no-op test',
      'mode':args.mode,'stress_seed':args.stress_seed,'calibration':args.calibration,
      'runtime_source_sha256':digest(ROOT/'src/zhixun/contest_next_runtime.py'),'reserved_raw_IDs_reused_from_prior_study':True,
      'adoption_conditions':'confirm mean/worst F1 and accuracy nonregression; both arms same-panel selection; full current train projection exact public parity; hypothesis only pending real platform projection check',
      'stream_definition':'five disjoint fit chunks; '+('no feature augmentation' if args.mode=='clean' else 'lognormal sensor gain sigma0.12')+'; repeat chunks in rounds6-10',
      'limitation':'single actual training batch; synthetic domains are not platform stages or proof of hidden recovery',
      'fit_ids_sha256':hashlib.sha256(json.dumps(sorted(tr.ids[i] for i in fit)).encode()).hexdigest(),
      'tune_ids':tune.ids,'reserved_confirm_ids':confirm.ids,'memory_cap':2048,'new_annotations':0,'public_fit_rows':0,'hidden_fit_rows':0}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    results={}
    for arm in ('current_only','readout_memory'):
        def stream(folder,rec,arm=arm):
            parent=copy.deepcopy(initial);memory=None;history=[]
            for index in range(1,11):
                s=(index-1)%5;current=chunks[s];pool,memory,mem=merge_training(current,memory,forbidden_ids=(*tune.ids,*confirm.ids))
                start=time.process_time()
                if arm=='current_only':candidate,_,info=candidate_for('A',parent,current,index,time.monotonic()+180)
                else:candidate,_,info=candidate_for('A',parent,current,index,time.monotonic()+180,readout_training=pool if mem['replayed_past_rows'] else None)
                cpu=time.process_time()-start;before,bc=metric(parent,tune.x*gains[s],tune.y);after,ac=metric(candidate,tune.x*gains[s],tune.y)
                eligible,why=decision('A',bc,before,after,bc,ac) if args.calibration=='published' else gas_promotion(before,after,bc,ac)
                if eligible:parent=candidate
                row={'round':index,'domain':s,'before':before,'after':after,'adopted':eligible,'reason':why,'memory':mem,'fit_cpu':cpu,'method':info}
                history.append(row);rec.log(index,{**scalar_points(after,'candidate'),'decision/adopted':int(eligible),'memory/readout_rows':mem['readout_rows'],'fit_cpu':cpu})
                print('STREAM',arm,index,after['macro_f1'],'adopt',eligible,flush=True)
            final={}
            for i,g in enumerate([np.ones(128)] if args.mode=='clean' else [*gains,np.ones(128),np.exp(np.random.default_rng(args.stress_seed+991).normal(0,.12,128))]):
                m,c=metric(parent,confirm.x*g,confirm.y);final[str(i)]={'overall':m,'classes':c};rec.log(20+i,scalar_points(m,f'reserved_domain_{i}'))
            parent.save(folder/'checkpoint.npz')
            return {'rounds':history,'reserved_confirmation':final,'mean_F1':float(np.mean([v['overall']['macro_f1'] for v in final.values()])),
              'worst_F1':min(v['overall']['macro_f1'] for v in final.values()),'mean_accuracy':float(np.mean([v['overall']['accuracy'] for v in final.values()])),
              'fit_cpu':sum(r['fit_cpu'] for r in history),'checkpoint_sha256':digest(folder/'checkpoint.npz')}
        results[arm]=record(study,'A-'+arm,config,stream)
    def noop(folder,rec):
        # The fixed official panel supplies the full same train projection each
        # round. Memory must then be an exact no-op, not a public-score tweak.
        parent=load_model(ROOT/('artifacts/a-study-sdk-20261126T144653-87f1/A-docker-fixture/checkpoint.npz' if args.calibration=='published' else 'artifacts/a-study-sdk-20261124T122451-75a3/A-docker-fixture/checkpoint.npz'))
        pooled,memory,info=merge_training(tr,tr,forbidden_ids=va.ids)
        old,_,_=candidate_for('A',parent,tr,4,time.monotonic()+180);new,_,_=candidate_for('A',parent,tr,4,time.monotonic()+180,readout_training=pooled if info['replayed_past_rows'] else None)
        np.testing.assert_array_equal(old.predict(va.x),new.predict(va.x));assert pooled is tr
        rec.log(0,{'prediction/max_abs_delta':0.,'memory/replayed_rows':0,'public/rows':len(va.y)})
        a,b=results['current_only'],results['readout_memory'];gate={k:b[k]>=a[k]-1e-12 for k in ('mean_F1','worst_F1','mean_accuracy')}
        print('MEMORY_RESULT',a['mean_F1'],b['mean_F1'],'WORST',a['worst_F1'],b['worst_F1'],'GATE',gate,flush=True)
        return {'confirmation':{k:{q:v[q] for q in ('mean_F1','worst_F1','mean_accuracy','fit_cpu')} for k,v in results.items()},
          'gate':{'pass':all(gate.values()),'checks':gate},'public_fixed_projection_max_abs_delta':0.,'adoption':'hypothesis_only_not_integrated_or_deployed'}
    record(study,'A-memory-fixed-projection-parity',config,noop);print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
