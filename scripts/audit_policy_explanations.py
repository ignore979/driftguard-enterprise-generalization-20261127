"""Post-hoc explanation consistency screen; no extra sampling or industrial fitting."""
from pathlib import Path
from datetime import UTC,datetime
import json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_takeover_study import record,scalar_points
from zhixun.data import digest,write_json
SOURCES={'full':'tri-c-abc-compare-20261127T141700','compact':'tri-c-abc-compare-20261127T141838'}
LIVE={'A':'a-study-sdk-20261127T142249-23f4/A-sampler','B':'b-study-sdk-20261127T142413-5907/B-sampler','C':'c-study-sdk-20261127T142552-d90f/C-sampler'}
def inspect(action,reason):
    text=reason.strip().lower()
    if action=='candidate' and ('check failed' in text or 'checks failed' in text or 'keep parent' in text or 'retain parent' in text):return False
    if action=='parent' and text in ('pass.','checks pass.','all checks pass.'):return False
    return True
def main():
    study=ROOT/'artifacts'/f'abc-study-policy-explanations-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'scope':'posthoc_literal_explanation_consistency_audit_not_new_sampling','seed':42,
      'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),
      'comparison':'same30 ABC old/new Sampler x full/compact plus30 new actual closed-loop decisions',
      'rule':'candidate reason must not claim checked failure or retain parent; parent must not explicitly say all pass',
      'rule_status':'additional posthoc screen discovered after original action/schema gate; historical run receipts retained unchanged',
      'adoption_conditions':'new sampler only with compact context and zero contradictions plus no decision/schema/industrial adoption regression',
      'case_sources':SOURCES,'actual_run_sources':LIVE,'new_annotations':0,'model_tokens':0}
    def op(folder,rec):
        summary={};problems=[]
        for i,(context,source) in enumerate(SOURCES.items()):
            summary[context]={}
            for role in ('previous','trained'):
                path=ROOT/'artifacts'/source/f'{role}_decisions.json';rows=json.loads(path.read_text(encoding='utf-8'));bad=[]
                for row in rows:
                    reason=json.loads(row['reply'])['reason']
                    if not inspect(row['action'],reason):bad.append({'task':row['task'],'round':row['round'],'action':row['action'],'reason':reason})
                summary[context][role]={'rows':len(rows),'contradictions':len(bad),'consistent_fraction':1-len(bad)/len(rows),'source_sha256':digest(path)}
                problems.extend({'context':context,'sampler':role,**r} for r in bad)
            rec.log(i,scalar_points(summary[context],context))
        live={}
        for i,(t,p) in enumerate(LIVE.items()):
            path=ROOT/'artifacts'/p/'result.json';d=json.loads(path.read_text(encoding='utf-8'));valid=correct=consistent=0
            for a in d['rounds']:
                answer=json.loads(a['model_response']);expected='candidate' if a['eligible'] and a['host_vote']!='reject' else 'parent'
                valid+=int(set(answer)=={'select','reason'} and isinstance(answer['reason'],str) and bool(answer['reason'].strip()))
                correct+=int(answer['select']==expected);consistent+=int(inspect(answer['select'],answer['reason']))
            live[t]={'rounds':len(d['rounds']),'valid':valid,'correct':correct,'consistent':consistent,'selected_rounds':d['selected_rounds'],'source_sha256':digest(path)}
            rec.log(10+i,scalar_points(live[t],t))
        acceptable=summary['compact']['trained']['contradictions']==0 and all(v['valid']==v['correct']==v['consistent']==v['rounds']==10 for v in live.values())
        return {'contexts':summary,'contradictory_explanations':problems,'actual_closed_loops':live,
          'new_sampler_allowed_with_compact_only':acceptable,'full_context_new_sampler_adopted':False,
          'selection':'new_sampler_with_compact_context' if acceptable else 'retain_previous_sampler',
          'industrial_model_quality_gain_from_sampler':False}
    r=record(study,'ABC-policy-explanation-audit',config,op);write_json(study/'adoption.json',r);print('EXPLANATION_AUDIT',study,r['selection'],flush=True)
if __name__=='__main__':main()
