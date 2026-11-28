from pathlib import Path
from datetime import datetime,UTC
import json,sys,subprocess
R=Path(r'C:\Users\35062\Desktop\driftguard企业赛\开发工程');sys.path[:0]=[str(R/'src'),str(R/'scripts'),str(R/'.research-deps')]
from run_takeover_study import record,scalar_points
from zhixun.data import digest,write_json
from audit_policy_explanations import inspect
sources={'original_full':R/'artifacts/a-study-sdk-20261128T112241-96c4/A-sampler','trained_compact':R/'artifacts/a-study-sdk-20261128T112425-f4b0/A-sampler'}
study=R/'artifacts'/f'abc-study-real-A-policy-comparison-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
cfg={'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'source_sha256':digest(Path(__file__)),
 'scope':'two actual ten-round A closed loops on same fixed authorized public panel and same grouped-gain CPU recipe',
 'comparison':'deployed e3ac/full versus already-trained z91/compact; weights and prompt compression both changed',
 'sources':{k:{'path':str(p),'sha256':digest(p/'result.json')} for k,p in sources.items()},'new_annotations':0,
 'adoption_conditions':'same industrial decisions/metrics; action/schema/explanation checks all correct; total tokens lower',
 'risk':'A grouped-gain industrial proposal is not production adopted after failed stress gate; Sampler is evaluated separately'}
def op(folder,rec):
 out={};decisions={}
 for i,(name,p) in enumerate(sources.items()):
  d=json.loads((p/'result.json').read_text(encoding='utf-8'));correct=valid=consistent=inp=token_out=0;actions=[]
  for a in d['rounds']:
   r=json.loads(a['model_response']);expected='candidate' if a['eligible'] and a['host_vote']!='reject' else 'parent'
   correct+=r['select']==expected;valid+=set(r)=={'select','reason'} and isinstance(r['reason'],str) and bool(r['reason'].strip());consistent+=inspect(r['select'],r['reason'])
   inp+=a['sampler_call']['input_tokens'];token_out+=a['sampler_call']['output_tokens'];actions.append(a['select'])
  out[name]={'rounds':len(d['rounds']),'correct':int(correct),'valid':int(valid),'consistent':int(consistent),'input_tokens':inp,'output_tokens':token_out,'total_tokens':inp+token_out,'selected_rounds':d['selected_rounds'],'validation':d['validation']};decisions[name]=actions
  rec.log(i,scalar_points(out[name],name))
 same=decisions['original_full']==decisions['trained_compact'];passed=same and all(out['trained_compact'][k]==10 for k in ('rounds','correct','valid','consistent')) and out['trained_compact']['total_tokens']<out['original_full']['total_tokens']
 print('POLICY',json.dumps(out,ensure_ascii=False),'PASS',passed,flush=True)
 return {'comparison':out,'same_industrial_decisions':same,'sampler_adoption_gate':passed,'selected_sampler':'trained_compact' if passed else 'original_full','industrial_model_adopted':False,'reason':'Industrial gain candidate still fails stress confirmation; Sampler result is separate'}
r=record(study,'A-real-Sampler-efficiency-and-semantics',cfg,op);write_json(study/'comparison.json',r);print('STUDY',study,flush=True)
