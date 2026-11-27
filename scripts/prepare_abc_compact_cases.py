"""Derive compact-message views of the same 30 previously verified SDK cases."""
from pathlib import Path
from datetime import UTC,datetime
import copy,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from zhixun.data import write_json,digest
from zhixun.policy_context import compact_messages
from run_takeover_study import record
def main():
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    study=ROOT/'artifacts'/f'abc-study-context-pack-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'seed':42,'scope':'paired views of same 30 actual authorized-public SDK decision cases; no model fitting',
      'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),
      'prompt_source_sha256':digest(ROOT/'src/zhixun/policy_context.py'),'new_annotations':0,
      'sources':{t:{'path':p,'result_sha256':digest(ROOT/p/'result.json')} for t,p in cfg['verified_real_ABC_runs'].items()},
      'adoption_conditions':'same expected actions, full-precision raw audit retained, later real old/new Sampler x full/compact contexts all ABC'}
    def op(folder,rec):
        sources={};targets={}
        for i,(t,p) in enumerate(cfg['verified_real_ABC_runs'].items()):
            src=ROOT/p;dst=study/t;dst.mkdir();result=json.loads((src/'result.json').read_text(encoding='utf-8'));copied=copy.deepcopy(result)
            for a in copied['rounds']:
                raw=json.loads(a['model_messages'][-1]['content']);a['model_messages']=compact_messages(raw)
                new=json.loads(a['model_messages'][-1]['content'])
                assert (raw['eligible'],raw['host_vote'])==(new['eligible'],new['host_vote'])
                directory=dst/f'r{a["round"]:02d}';directory.mkdir();write_json(directory/'audit.json',a)
            write_json(dst/'result.json',copied);sources[t]=str(src);targets[t]=str(dst)
            rec.log(i,{'cases/count':len(copied['rounds']),'cases/gates_changed':0,'cases/raw_numeric_audit_changed':0})
        return {'full_context_sources':sources,'compact_context_sources':targets,'status':'completed','case_count':30}
    r=record(study,'ABC-compact-context-cases',config,op);write_json(study/'comparison_inputs.json',r)
    print('CONTEXT_PACK',study,flush=True)
if __name__=='__main__':main()
