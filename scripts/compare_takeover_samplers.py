"""Compare persistent Samplers on the same 30 real SDK decision evidence snapshots."""
from __future__ import annotations
import argparse
from collections.abc import Mapping
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
import numpy as np
import pytrio
from transformers import AutoTokenizer
from zhixun.bearing_swanlab import PROJECT, WORKSPACE, connect, publish_run
from zhixun.data import digest, write_json
from zhixun.tracking import Recorder


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('prior', type=Path)
    ap.add_argument('trained', type=Path)
    ap.add_argument('tokenizer', type=Path)
    ap.add_argument('studies', type=Path, nargs=3)
    args = ap.parse_args()
    prior, trained = [json.loads(p.read_text(encoding='utf-8')) for p in (args.prior, args.trained)]
    if trained['status'] != 'completed':
        raise ValueError('Need the completed new Sampler comparison')
    cases = []
    for study in args.studies:
        result = json.loads((study/'result.json').read_text(encoding='utf-8'))
        for audit in result['rounds']:
            payload = json.loads(audit['model_messages'][-1]['content'])
            cases.append({'task': audit['dataset'], 'round': audit['round'], 'payload': payload,
                          'messages': audit['model_messages'], 'expected': 'candidate' if payload['eligible'] and payload['host_vote'] != 'reject' else 'parent',
                          'evidence_sha256': digest(study/f"r{audit['round']:02d}/audit.json")})
    if len(cases) != 30 or {c['task'] for c in cases} != set('ABC'):
        raise ValueError('Expected all three complete ten-round audit sequences')
    out = ROOT/'artifacts'/f'tri-c-abc-compare-{datetime.now(UTC):%Y%m%dT%H%M%S}'
    out.mkdir()
    config = {'scope': 'same_30_authorized_fixed_public_SDK_evidence_snapshots_not_closed_loop', 'seed': 42,
              'base_model': prior['base_model'], 'previous_sampler': prior['sampler_checkpoint_path'],
              'trained_sampler': trained['sampler_checkpoint_path'], 'new_annotation_rows': 0,
              'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'],cwd=ROOT,text=True).strip(),
              'source_sha256': digest(Path(__file__)), 'cases': [{k:v for k,v in c.items() if k != 'messages' and k != 'payload'} for c in cases],
              'adoption_rule': 'no loss in decision accuracy/schema/compliant effective selection for any A/B/C; lower tokens breaks a tie'}
    write_json(out/'registration.json', config)
    write_json(out/'cases.json', cases)
    print('STUDY', out, flush=True)
    recorder = Recorder(out,config,mode='offline',project=PROJECT,workspace=WORKSPACE)
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True)
    for c in cases:
        p = tokenizer.apply_chat_template(c['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        c['tokens'] = p['input_ids'] if isinstance(p,Mapping) else p
    service = pytrio.ServiceClient()
    results = {}
    decisions = {}
    cpu, wall = time.process_time(),time.perf_counter()
    for i,(phase,path) in enumerate((('previous',prior['sampler_checkpoint_path']),('trained',trained['sampler_checkpoint_path']))):
        client = service.create_sampling_client(base_model=prior['base_model'],model_path=path)
        rows = []
        for start in range(0,len(cases),4):
            queue=[client.sample(prompt=pytrio.ModelInput.from_ints(tokens=[int(t) for t in c['tokens']]),num_samples=1,
                                 sampling_params=pytrio.SamplingParams(max_tokens=160,temperature=0,seed=42)) for c in cases[start:start+4]]
            for c,f in zip(cases[start:start+4],queue,strict=True):
                response=f.result(timeout=120)
                answer=tokenizer.decode(response.sequences[0].tokens,skip_special_tokens=True).strip()
                try:
                    parsed=json.loads(answer)
                    valid=isinstance(parsed,dict) and set(parsed)=={'select','reason'} and parsed['select'] in ('parent','candidate') and isinstance(parsed['reason'],str) and bool(parsed['reason'].strip())
                except (TypeError,json.JSONDecodeError):
                    parsed,valid={},False
                action=parsed.get('select') if valid else None
                effective='candidate' if c['expected']=='candidate' and action=='candidate' else 'parent'
                main='macro_f1' if c['task']=='A' else 'rmse'
                selected=c['payload'][effective][main]
                oracle=c['payload'][c['expected']][main]
                rows.append({'task':c['task'],'round':c['round'],'expected':c['expected'],'action':action,
                             'valid':valid,'correct':action==c['expected'],'effective':effective,
                             'selected_main_metric':selected,'oracle_main_metric':oracle,'reply':answer,
                             'input_tokens':response.input_tokens,'output_tokens':response.output_tokens})
            write_json(out/f'{phase}_decisions.json',rows)
            print(phase,len(rows),flush=True)
        stats={}
        for task in 'ABC':
            subset=[r for r in rows if r['task']==task]
            stats[task]={'rows':len(subset),'accuracy':sum(r['correct'] for r in subset)/len(subset),
                         'schema_compliance':sum(r['valid'] for r in subset)/len(subset),
                         'effective_adoptions':sum(r['effective']=='candidate' for r in subset),
                         'output_tokens':sum(r['output_tokens'] for r in subset),
                         'input_tokens':sum(r['input_tokens'] for r in subset),
                         'mean_metric_regret':float(np.mean([(r['oracle_main_metric']-r['selected_main_metric']) if task=='A' else
                                                           (r['selected_main_metric']-r['oracle_main_metric']) for r in subset]))}
        results[phase]=stats
        decisions[phase]=rows
        recorder.log(i,{f'{phase}/{t}/{k}':v for t,s in stats.items() for k,v in s.items()})
    before,after=results['previous'],results['trained']
    safe=all(after[t]['accuracy']>=before[t]['accuracy'] and after[t]['schema_compliance']>=before[t]['schema_compliance'] and
             after[t]['mean_metric_regret']<=before[t]['mean_metric_regret'] for t in 'ABC')
    original_tokens=sum(v['output_tokens'] for v in before.values())
    new_tokens=sum(v['output_tokens'] for v in after.values())
    earlier_recommends_new=trained['adoption']=='trained'
    use=safe and earlier_recommends_new and (new_tokens<original_tokens or any(after[t]['accuracy']>before[t]['accuracy'] for t in 'ABC'))
    selected=trained['sampler_checkpoint_path'] if use else prior['sampler_checkpoint_path']
    result={'status':'completed','metrics':results,'selected_sampler_checkpoint_path':selected,
            'adoption':'trained' if use else 'previous','abc_gate':safe,'held_engine_decision':trained['adoption'],
            'changed_effective_artifact_decisions':sum(a['effective']!=b['effective'] for a,b in zip(decisions['previous'],decisions['trained'],strict=True)),
            'resources':{'cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-wall,
                         'previous_input_tokens':sum(v['input_tokens'] for v in before.values()),'previous_output_tokens':original_tokens,
                         'trained_input_tokens':sum(v['input_tokens'] for v in after.values()),'trained_output_tokens':new_tokens,'new_annotation_rows':0}}
    recorder.log(2,{f'resources/{k}':v for k,v in result['resources'].items()})
    recorder.finish()
    write_json(out/'run.json',result)
    receipt=publish_run(ROOT,out,config,connect())
    result['tracking']=receipt
    write_json(out/'run.json',result)
    print('RESULT',out,result['adoption'],receipt.get('cloud_url',''),flush=True)


if __name__=='__main__':
    main()
