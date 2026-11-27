"""Keep exact fresh replay decisions/evidence/devices while compacting prompt/reason tokens."""
from pathlib import Path
from datetime import UTC,datetime
import json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from zhixun.policy_context import compact_messages
from zhixun.data import digest,write_json
from zhixun.tracking import Recorder
from zhixun.bearing_swanlab import PROJECT,WORKSPACE,connect,publish_run
def main():
    source=Path(sys.argv[1]).resolve();reg=json.loads((source/'registration.json').read_text(encoding='utf-8'));summ=json.loads((source/'summary.json').read_text(encoding='utf-8'))
    out=ROOT/'artifacts'/f'c-policy-compact-{datetime.now(UTC):%Y%m%dT%H%M%S}';out.mkdir()
    config={**reg,'study':out.name,'source_replay':str(source),'source_replay_registration_sha256':digest(source/'registration.json'),
      'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':digest(Path(__file__)),
      'prompt_source_sha256':digest(ROOT/'src/zhixun/policy_context.py'),
      'transformation':'8-significant-figure display metrics; history last2; shorter invariant rule; pass/hold reason. Raw full-precision evidence/gates unchanged.',
      'new_annotations':0,'compact_policy_context':True}
    write_json(out/'registration.json',config);rec=Recorder(out,config,mode='offline',project=PROJECT,workspace=WORKSPACE);start=time.process_time()
    summary={}
    for i,split in enumerate(('training','evaluation')):
        assert digest(source/f'{split}.jsonl')==summ[split]['sha256'];rows=[]
        for line in (source/f'{split}.jsonl').read_text(encoding='utf-8').splitlines():
            row=json.loads(line);payload=json.loads(row['messages'][-1]['content']);action='candidate' if payload['eligible'] and payload['host_vote']!='reject' else 'parent'
            assert json.loads(row['completion'])['select']==action
            row['messages']=compact_messages(payload)
            assert row['messages']==compact_messages(json.loads(row['messages'][-1]['content']))
            row['completion']=json.dumps({'select':action,'reason':'Pass.' if action=='candidate' else 'Hold.'},separators=(',',':'))
            rows.append(row)
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        (out/f'{split}_evidence.json').write_bytes((source/f'{split}_evidence.json').read_bytes())
        summary[split]={**summ[split],'sha256':digest(out/f'{split}.jsonl')}
        rec.log(i,{'corpus/rows':len(rows),'corpus/decisions_changed':0,'corpus/device_partitions_changed':0})
    write_json(out/'summary.json',summary);rec.log(99,{'resources/cpu_seconds':time.process_time()-start,'resources/new_annotations':0,'execution/completed':1});rec.finish()
    write_json(out/'execution.json',{'status':'completed','config':config,'summary':summary})
    try:r=publish_run(ROOT,out,config,connect())
    except Exception as e:r={'status':'sync_pending','failure_type':type(e).__name__,'cloud_record_verified':False}
    write_json(out/'tracking.json',r);print('COMPACT_CORPUS',out,r.get('status'),flush=True)
if __name__=='__main__':main()
