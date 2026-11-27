"""Paired real-data microbenchmarks of exact, prediction-preserving optimizations."""
from pathlib import Path
from datetime import UTC,datetime
from unittest.mock import patch
import copy,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_takeover_study import record,scalar_points
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.contest_next_runtime import load_model,candidate_for
from zhixun.a_next_round import train_candidate
from zhixun.stage_calibration import fit_gas_calibration,GAS_KEY
from zhixun.c_generalization_runtime import complete_candidate
from zhixun.c_shadow import prefix
def main():
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    study=ROOT/'artifacts'/f'abc-study-exact-efficiency-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'script_sha256':digest(Path(__file__)),'scope':'paired CPU benchmark on unchanged authorized training data; not platform resource prediction',
      'data':{t:verify_inputs(t,ROOT) for t in 'AC'},'sampler_control':cfg['sampler_checkpoint_path'],
      'A_comparison':'original two-readout fit vs deferred overwritten readout, alternating order 60 repeats x rounds1/4/10',
      'C_comparison':'old panel-bound refit behavior vs panel-independent fit cache, four distinct panels, same training/native parent',
      'adoption_conditions':'exact tensors/metadata/probabilities and zero C prediction delta; every actual panel still evaluated; changed training/parent invalidates; regression tests pass',
      'model_tokens':0,'new_annotations':0,'adoption_scope':'only exact computation optimizations; no predictive-model or Sampler substitution'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def a_bench(folder,rec):
        parent=load_model(ROOT/cfg['selected_checkpoints']['A']);tr,va=[load_dataset(ROOT/f'data/A/{s}.jsonl',parent,'A') for s in ('train','validation')];verify_split(tr,va)
        p=parent.meta[GAS_KEY];params={k:p[k] for k in ('noise','share','toluene_penalty')}
        values={};maxdiff=0.
        for index in (1,4,10):
            cpu={'old':0.,'new':0.};wall={'old':[],'new':[]}
            for rep in range(60):
                models={}
                for variant in (('old','new') if rep%2==0 else ('new','old')):
                    start=time.process_time();t=time.perf_counter()
                    if variant=='old':
                        m,_,_=train_candidate(parent,tr,index,time.monotonic()+180)
                        m,_=fit_gas_calibration(m,tr.x,tr.y,**params)
                    else:
                        with patch.dict(os.environ,{'DRIFTGUARD_A_GAIN_CALIBRATION':'1'}):m,_,_=candidate_for('A',parent,tr,index,time.monotonic()+180)
                    cpu[variant]+=time.process_time()-start;wall[variant].append(time.perf_counter()-t);models[variant]=m
                if rep==0:
                    assert models['old'].meta==models['new'].meta
                    for part in ('params','first','second'):
                        for name,a in getattr(models['old'],part).items():np.testing.assert_array_equal(a,getattr(models['new'],part)[name])
                    diff=float(np.max(np.abs(models['old'].predict(va.x)-models['new'].predict(va.x))));maxdiff=max(maxdiff,diff)
                    np.testing.assert_array_equal(models['old'].predict(va.x),models['new'].predict(va.x))
            values[str(index)]={'cpu_seconds_60_repeats':cpu,'median_wall_seconds':{k:float(np.median(v)) for k,v in wall.items()},'prediction_max_abs_delta':maxdiff}
            rec.log(index,scalar_points(values[str(index)],f'round{index}'));print('A_BENCH',index,values[str(index)],flush=True)
        before=sum(v['cpu_seconds_60_repeats']['old'] for v in values.values());after=sum(v['cpu_seconds_60_repeats']['new'] for v in values.values())
        return {'measurements':values,'total_old_cpu':before,'total_new_cpu':after,'cpu_reduction_percent':100*(1-after/before),
                'prediction_max_abs_delta':maxdiff,'adoption':'exact optimization only; synthetic round mix, not platform timing'}
    record(study,'A-exact-readout-efficiency',config,a_bench)
    def c_bench(folder,rec):
        parent=prefix(load_model(ROOT/cfg['selected_checkpoints']['C']));tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',parent,'C') for s in ('train','validation')];verify_split(tr,va)
        raw=folder/'raw.npz';parent.save(raw);raw_sha=digest(raw);state=folder/'cache-state';state.mkdir()
        results=[]
        for i in range(4):
            start=time.process_time();old,_=complete_candidate(parent,tr,i+1,time.monotonic()+180,raw_sha=raw_sha,panel_revision=f'panel{i}',state=None);old_cpu=time.process_time()-start
            start=time.process_time();new,info=complete_candidate(parent,tr,i+1,time.monotonic()+180,raw_sha=raw_sha,panel_revision=f'panel{i}',state=state);new_cpu=time.process_time()-start
            x=va.x[i::4];a,b=old.predict(x),new.predict(x);np.testing.assert_array_equal(a,b)
            row={'panel':i,'validation_rows':len(x),'old_fit_cpu':old_cpu,'new_fit_cpu':new_cpu,'cache_hit':info['cache_hit'],'prediction_max_abs_delta':float(np.max(np.abs(a-b)))}
            assert info['requires_current_panel_gate'];rec.log(i,scalar_points(row));results.append(row);print('C_BENCH',row,flush=True)
        before=sum(v['old_fit_cpu'] for v in results);after=sum(v['new_fit_cpu'] for v in results)
        assert [r['cache_hit'] for r in results]==[False,True,True,True]
        return {'rounds':results,'total_old_cpu':before,'total_new_cpu':after,'cpu_reduction_percent':100*(1-after/before),
                'adoption':'exact proposal computation reuse; no adoption decisions cached; platform changes in training/native weights invalidate'}
    record(study,'C-exact-changing-panel-cache',config,c_bench);print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
