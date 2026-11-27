"""Preserve interrupted SDK arms using actual completed audits, without inventing results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from zhixun.data import digest,write_json


def preserve_interruption(study: Path, error_type: str):
    study=study.resolve()
    study.relative_to(ROOT/'artifacts')
    registration=json.loads((study/'registration.json').read_text(encoding='utf-8'))
    arms=[p for p in study.iterdir() if p.is_dir() and p.name.startswith(registration['task']+'-')]
    if len(arms)!=1:raise ValueError('Expected one SDK arm')
    arm=arms[0]
    if (arm/'result.json').exists():
        # A completed experiment with a failed upload keeps its original journal.
        return arm
    audits=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(arm.glob('r*/audit.json'))]
    points=[]
    key='macro_f1' if registration['task']=='A' else 'rmse'
    for row in audits:
        selected=row['after'] if row['select']=='candidate' else row['before']
        scalars={f'selected/{key}':selected[key],'decision/adopted':int(row['select']=='candidate'),
                 'round/wall_seconds':row['elapsed_seconds']}
        if 'resources' in row:scalars['round/cpu_seconds']=row['resources']['cpu_seconds']
        for name in ('input_tokens','output_tokens'):
            if name in row.get('sampler_call',{}):scalars['pytrio/'+name]=row['sampler_call'][name]
        points.append({'step':row['round'],'metrics':scalars})
    points.append({'step':999,'metrics':{'execution/completed':0,'execution/confirmed_rounds':len(audits),
                                        'resources/unconfirmed_round_cost_unknown':1}})
    config={**registration,'status':'interrupted','error_type':error_type,
            'resource_coverage':'confirmed completed rounds only; failing round unknown',
            'recovery':'retained original audits, received checkpoints and hashed mounted state; no fabricated completion'}
    result={'status':'interrupted','error_type':error_type,'publish_configuration':config,
            'publish_metrics':points,'rounds':audits,'selected_rounds':[a['round'] for a in audits if a['select']=='candidate'],
            'confirmed_checkpoint_files':{str(p.relative_to(arm)):digest(p) for p in arm.glob('r*/received/checkpoint.npz')}}
    write_json(arm/'result.json',result)
    write_json(arm/'failure.json',{'error_type':error_type,'status':'interrupted'})
    print('PRESERVED_INTERRUPTION',arm,len(audits),flush=True)
    return arm


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study',type=Path);ap.add_argument('error_type')
    args=ap.parse_args();preserve_interruption(args.study,args.error_type)
