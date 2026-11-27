"""Read-only four-way public-panel confirmation of the final Linux artifacts."""
import argparse
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
from run_phase2_models import rows,stages,measured
from run_generalization_study import checks
from run_takeover_study import CURRENT,record,scalar_points,metadata
from zhixun.contest_next_runtime import load_model
from zhixun.data import digest,load_dataset,verify_inputs,write_json
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('task',choices=list('ABC'));ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();t=args.task
    cfg=json.loads(args.config.read_text(encoding='utf-8'));old=json.loads((ROOT/'configs/enterprise_stage_floor_20261126.json').read_text(encoding='utf-8'))
    paths={'official':ROOT/f'data/{t}/checkpoint.npz','evaluated_20261124':ROOT/'artifacts'/CURRENT[t],
           'phase2':ROOT/old['selected_checkpoints'][t],'generalization':ROOT/cfg['selected_checkpoints'][t]}
    va=load_dataset(ROOT/f'data/{t}/validation.jsonl',load_model(paths['official']),t);groups=metadata(t,'validation');phase=stages(t,rows(t,'validation'))
    study=ROOT/'artifacts'/f'{t.lower()}-study-generalization-panel-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':t,'seed':42,'data':verify_inputs(t,ROOT),'scope':'fixed_authorized_public_validation_Linux_checkpoints_read_only',
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':digest(Path(__file__)),
        'comparison':'official vs evaluated Nov24 vs phase2 confirmed vs new Linux generalization',
        'checkpoint_sha256':{n:digest(p) for n,p in paths.items()},'adoption_conditions':cfg['selection_conditions'],
        'sampler_control':cfg['sampler_checkpoint_path'],'new_annotation_rows':0,'fitting_rows':0,'model_tokens':0,
        'stage_proxy':'source order A, bearing B, source subset C; not platform score stages'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def evaluate(folder,rec):
        metrics={};pred={}
        for step,(name,p) in enumerate(paths.items()):
            cpu=time.process_time();m=load_model(p);metrics[name]=measured(t,m,va,groups,phase);pred[name]=m.predict(va.x)
            rec.log(step,{**scalar_points(metrics[name],name),name+'/prediction_cpu_seconds':time.process_time()-cpu})
        if t=='C':decision=checks(t,metrics['phase2'],metrics['generalization'])
        else:decision={'pass':bool(np.allclose(pred['phase2'],pred['generalization'],atol=2e-8,rtol=1e-10)),'action':'retain_confirmed_'+t}
        rec.log(10,{'decision/confirmed':int(decision['pass'])})
        np.savez_compressed(folder/'predictions.npz',y=va.y,**pred)
        print('PUBLIC_PANEL',t,{n:v['overall'] for n,v in metrics.items()},decision,flush=True)
        return {'metrics':metrics,'adoption':decision,'public_rows':len(va.y),'panel_ids_sha256':__import__('hashlib').sha256(json.dumps(va.ids).encode()).hexdigest()}
    result=record(study,t+'-final-public-paired',config,evaluate)
    if not result['adoption']['pass']:raise SystemExit('Final deployment panel gate failed')

if __name__=='__main__':main()
