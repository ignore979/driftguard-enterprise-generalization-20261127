"""Read-only four-way release verification on one unchanged authorized public panel."""
from __future__ import annotations
import argparse
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'.research-deps'),str(ROOT/'scripts')]
from run_phase2_models import measured,stages,rows,stage_gate
from run_takeover_study import CURRENT,metadata,record,scalar_points
from zhixun.contest_next_runtime import load_model
from zhixun.data import digest,load_dataset,verify_inputs,write_json
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=list('ABC'));ap.add_argument('--config',type=Path,required=True)
    args=ap.parse_args();task=args.task
    selected=json.loads(args.config.read_text(encoding='utf-8'))
    prior=json.loads((ROOT/'configs/enterprise_takeover_20261125.json').read_text(encoding='utf-8'))
    paths={'official_start':ROOT/f'data/{task}/checkpoint.npz',
           'evaluated_20261124':ROOT/'artifacts'/CURRENT[task],
           'phase1_20261126':ROOT/prior['selected_checkpoints'][task],
           'phase2_20261126':ROOT/selected['selected_checkpoints'][task]}
    data=load_dataset(ROOT/f'data/{task}/validation.jsonl',load_model(paths['official_start']),task)
    groups=metadata(task,'validation');phase=stages(task,rows(task,'validation'))
    config={'task':task,'seed':42,'scope':'local_fixed_authorized_public_validation_Linux_checkpoints',
            'comparison':'official_start vs evaluated_20261124 vs phase1_20261126 vs phase2_20261126',
            'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':digest(Path(__file__)),'data':verify_inputs(task,ROOT),
            'checkpoints':{k:{'path':str(p.relative_to(ROOT)),'sha256':digest(p)} for k,p in paths.items()},
            'adoption_conditions':selected['selection_conditions'],
            'sampler_control':selected['sampler_checkpoint_path'],'fitting_rows':0,'new_annotation_rows':0,
            'stage_proxy':'source-order blocks A; bearing B; source subsets C; these are not platform phases',
            'industrial_training_environment':'Linux CPU; read-only paired analysis uses local CPU',
            'new_hidden_or_formal_evaluation':False}
    study=ROOT/'artifacts'/f'{task.lower()}-study-stage-release-{datetime.now(UTC):%Y%m%dT%H%M%S}'
    study.mkdir();write_json(study/'registration.json',config)
    def operation(folder,rec):
        metrics={};prediction={}
        for step,(role,path) in enumerate(paths.items()):
            started=time.process_time();model=load_model(path)
            metrics[role]=measured(task,model,data,groups,phase);prediction[role]=model.predict(data.x)
            rec.log(step,{**scalar_points(metrics[role],role),role+'/inference_cpu_seconds':time.process_time()-started})
        before,after=metrics['phase1_20261126'],metrics['phase2_20261126']
        decision=stage_gate(task,before,after) if task!='C' else {
            'pass':bool(np.allclose(prediction['phase1_20261126'],prediction['phase2_20261126'],atol=2e-8,rtol=1e-10)),
            'action':'retain_existing_C_policy','max_abs_delta':float(np.max(np.abs(prediction['phase1_20261126']-prediction['phase2_20261126'])))}
        rec.log(10,{'decision/confirmed':int(decision['pass'])})
        write_json(folder/'panel_ids.json',data.ids)
        print('PAIRED_RELEASE',task,{k:v['overall'] for k,v in metrics.items()},decision,flush=True)
        return {'metrics':metrics,'decision_vs_phase1':decision,'public_rows':len(data.y)}
    result=record(study,task+'-release-paired',config,operation)
    if not result['decision_vs_phase1']['pass']:raise SystemExit('Release adoption gate failed')


if __name__=='__main__':main()
