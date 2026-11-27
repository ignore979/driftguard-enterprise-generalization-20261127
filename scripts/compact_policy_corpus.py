"""Preserve verified real decisions and device splits, shorten only supervised reason wording."""
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
from zhixun.data import digest,write_json
from zhixun.bearing_swanlab import PROJECT,WORKSPACE,connect,publish_run
from zhixun.tracking import Recorder

def main():
    source=Path(sys.argv[1]).resolve();registration=json.loads((source/'registration.json').read_text(encoding='utf-8'))
    summary=json.loads((source/'summary.json').read_text(encoding='utf-8'))
    out=ROOT/'artifacts'/f'c-policy-compact-{datetime.now(UTC):%Y%m%dT%H%M%S}';out.mkdir()
    config={**registration,'study':out.name,'source_real_replay':str(source.relative_to(ROOT)),
            'source_real_replay_registration_sha256':digest(source/'registration.json'),
            'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':digest(Path(__file__)),'transformation':'only shorten reason text; preserve prompts, actions, evidence and prior engine partitions',
            'adoption_conditions':'same-engine holdout actions/schema/safety nonregression; fewer output tokens breaks ties; new 30-case ABC comparison required',
            'seed':42,'new_annotation_rows':0}
    write_json(out/'registration.json',config);rec=Recorder(out,config,mode='offline',project=PROJECT,workspace=WORKSPACE)
    started=time.perf_counter();new_summary={}
    for step,split in enumerate(('training','evaluation')):
        path=source/f'{split}.jsonl';assert digest(path)==summary[split]['sha256']
        rows=[]
        for s in path.read_text(encoding='utf-8').splitlines():
            row=json.loads(s);payload=json.loads(row['messages'][-1]['content']);action='candidate' if payload['eligible'] and payload['host_vote']!='reject' else 'parent'
            assert json.loads(row['completion'])['select']==action
            row['completion']=json.dumps({'select':action,'reason':'Checks pass.' if action=='candidate' else 'Keep parent.'})
            rows.append(row)
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        evidence=source/f'{split}_evidence.json';(out/evidence.name).write_bytes(evidence.read_bytes())
        new_summary[split]={**summary[split],'sha256':digest(out/f'{split}.jsonl')}
        rec.log(step,{'corpus/rows':len(rows),'corpus/actions_changed':0,'corpus/prompts_changed':0,'corpus/evidence_changed':0})
    write_json(out/'summary.json',new_summary)
    rec.log(2,{'resources/wall_seconds':time.perf_counter()-started,'resources/new_annotation_rows':0,'execution/completed':1});rec.finish()
    write_json(out/'execution.json',{'status':'completed','summary':new_summary,'config':config})
    receipt=publish_run(ROOT,out,config,connect());write_json(out/'tracking.json',receipt)
    print('COMPACT_CORPUS',out,receipt['status'],receipt.get('cloud_url'),flush=True)

if __name__=='__main__':main()
