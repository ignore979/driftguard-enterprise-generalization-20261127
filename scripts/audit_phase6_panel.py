"""Same authorized public panel: start, confirmed parent, and unadopted research candidates."""
from pathlib import Path
from datetime import UTC,datetime
import sys,os,json,time,subprocess
ROOT=Path.cwd();sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import measured,rows,stages
from run_takeover_study import record,metadata,scalar_points
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_split,verify_inputs,digest,write_json
from zhixun.c_condition_mix import enable_condition_mix
SELECTION={
 'A':{'tangent_trial':'a-study-tangent-20261128T141601/A-tangent-0.01-0.12'},
 'B':{'interval_rejected':'b-study-interval-20261128T142442/B-interval-share0.25-balancedFalse'},
 'C':{'deployed_loss_trial':'c-study-deployed-loss-20261128T144545/C-deployed-asym0.0-balancedFalse-fixed-public','condition_mix_trial':'c-study-condition-mixture-20261129T011754/C-mixture0-fixed-public'}}
def benchmark(models,x):
    times={n:[] for n in models};names=list(models)
    for m in models.values():m.predict(x)
    for block in range(7):
        for n in (names if block%2==0 else names[::-1]):
            cpu,wall=time.process_time(),time.perf_counter()
            for _ in range(128):models[n].predict(x)
            times[n].append({'cpu_seconds_per_call':(time.process_time()-cpu)/128,'wall_seconds_per_call':(time.perf_counter()-wall)/128})
    return {n:{'calls':896,'batch_rows':len(x),'median_cpu_seconds_per_call':float(np.median([r['cpu_seconds_per_call'] for r in v])),'median_wall_seconds_per_call':float(np.median([r['wall_seconds_per_call'] for r in v])),'raw_blocks':v} for n,v in times.items()}
def main():
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));study=ROOT/'artifacts'/f'abc-study-phase6-panel-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir();index={}
    for task in 'ABC':
        official=load_model(ROOT/f'data/{task}/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/{task}/{s}.jsonl',official,task) for s in ('train','validation')];verify_split(tr,va);groups=metadata(task,'validation');phase=stages(task,rows(task,'validation'))
        config={'task':task,'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'data':verify_inputs(task,ROOT),'candidate_sources':SELECTION[task],'scope':'reused_fixed_authorized_public_validation; checkpoint-only audit, no fitting or selection on public labels','comparison':'official bundled start, current confirmed Linux-trained checkpoints, frozen research candidates','adoption_conditions':'research candidates remain rejected or trial-only unless every preregistered train-side and public risk gate passes','sampler_control':cfg['sampler_checkpoint_path'],'training_rows_this_audit':0,'new_annotations':0,'resource_scope':'Windows CPU single process warm 128-row batch, 7 alternating blocks x128 calls; not platform total CPU'}
        def operation(folder,rec,task=task):
            paths={'official_start':ROOT/f'data/{task}/checkpoint.npz','confirmed':ROOT/cfg['selected_checkpoints'][task],**{n:ROOT/'artifacts'/p/'checkpoint.npz' for n,p in SELECTION[task].items()}}
            models={};stats={};gates={};hashes={}
            for step,(n,p) in enumerate(paths.items()):
                m=load_model(p)
                if n=='interval_rejected':
                    from zhixun.b_interval_readout import enable_interval
                    m=enable_interval(m)
                if n=='condition_mix_trial':m=enable_condition_mix(m)
                models[n]=m;stats[n]=measured(task,m,va,groups,phase);hashes[n]=digest(p);rec.log(step,scalar_points(stats[n],n))
                if n not in ('official_start','confirmed'):
                    gatefile=p.parent/'result.json';gates[n]=json.loads(gatefile.read_text(encoding='utf-8'))['gate']
            bench=benchmark({n:m for n,m in models.items() if n!='official_start'},va.x[:128]);rec.log(20,scalar_points(bench,'warm_prediction'))
            selected='confirmed';print('AUDIT',task,{n:v['overall'] for n,v in stats.items()},'SELECTED',selected,flush=True)
            return {'metrics':stats,'training_gate_decisions':gates,'checkpoint_sha256':hashes,'warm_prediction':bench,'selected':selected,'selection_scope':'no production replacement; experiments preserve existing submission'}
        index[task]=record(study,task+'-paired-panel-and-resource-audit',config,operation)
    write_json(study/'paired_results.json',index);write_json(ROOT/'artifacts/phase6-paired-audit-pointer.json',{'study':str(study.relative_to(ROOT))});print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
