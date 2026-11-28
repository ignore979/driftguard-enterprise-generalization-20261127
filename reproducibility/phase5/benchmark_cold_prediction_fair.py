from pathlib import Path
from datetime import datetime,UTC
import subprocess,sys,json,statistics,shutil,os
os.environ["DRIFTGUARD_DEFER_SWANLAB_SYNC"]="1"
R=Path(r'C:\Users\35062\Desktop\driftguard企业赛\开发工程');S=Path(__file__).parent;sys.path[:0]=[str(R/'src'),str(R/'scripts'),str(R/'.research-deps')]
from run_takeover_study import record,scalar_points
from zhixun.data import digest,write_json,verify_inputs
base='driftguard-a-gatefix:20261127';tag='driftguard-predict-efficiency:20261128'
study=R/'artifacts'/f'abc-study-cold-prediction-fair-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir();control=study/'control';control.mkdir()
container=subprocess.check_output(['docker','create','--network','none',base],text=True).strip()
try:
 info=json.loads(subprocess.check_output(['docker','inspect',container]))[0];assert info['Config']['Image']==base
 for n in ('src','contest_submission.py','harness.py'):subprocess.run(['docker','cp',container+':/app/'+n,str(control/n)],check=True)
finally:subprocess.run(['docker','rm',container],check=True,stdout=subprocess.DEVNULL)
cps={'A':'a-study-sdk-20261126T144653-87f1/A-docker-fixture','B':'b-study-sdk-20261126T144703-0a91/B-docker-fixture','C':'c-study-sdk-20261126T144713-2d80/C-docker-fixture'}
for task,rel in cps.items():
 cp=R/'artifacts'/rel
 with (R/f'data/{task}/validation.jsonl').open(encoding='utf-8') as stream:row=json.loads(next(stream))
 request=study/f'{task}-input.json';request.write_text(json.dumps({'task':'classification' if task=='A' else 'regression','inputs':row['inputs']})+'\n',encoding='utf-8')
 config={'task':task,'seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'source_sha256':digest(Path(__file__)),'worker_sha256':digest(S/'cold_prediction_worker_fair.py'),
 'data':verify_inputs(task,R),'checkpoint_sha256':digest(cp/'checkpoint.npz'),'scope':'12 cold single-request processes per source, alternating order, same Linux container and libraries; not platform total CPU',
 'comparison':'v8 original imports vs lazy prediction imports; identical actual industrial checkpoints','adoption_conditions':'every output byte-identical, median CPU/wall lower; all public stream parity required separately',
 'filesystem_control':'both old and new source copied to same tmpfs before timings; 12 paired cold child processes, order alternates','earlier_benchmark_excluded':'abc-study-cold-prediction-20261128T114548: mismatched source filesystem locations','new_annotations':0,'tokens':0}
 def op(folder,rec):
  args=['docker','run','--rm','--read-only','--network','none','--cap-drop','ALL','--security-opt','no-new-privileges','--tmpfs','/tmp:rw,nosuid,nodev,size=16m,mode=1777',
   '--mount',f'type=bind,source={control},target=/control,readonly','--mount',f'type=bind,source={cp},target=/model,readonly',
   '--mount',f'type=bind,source={request},target=/bench-input.json,readonly','--mount',f'type=bind,source={S/"cold_prediction_worker_fair.py"},target=/worker.py,readonly','--entrypoint','python3',tag,'/worker.py']
  p=subprocess.run(args,capture_output=True,text=True,timeout=300);(folder/'docker.stderr').write_text(p.stderr,encoding='utf-8');p.check_returncode();out=json.loads(p.stdout);summary={}
  for name in ('old','new'):
   values=[r for r in out['rows'] if r['kind']==name];summary[name]={k:statistics.median(r[k] for r in values) for k in ('cpu_seconds','wall_seconds')}
  saved={k:100*(1-summary['new'][k]/summary['old'][k]) for k in ('cpu_seconds','wall_seconds')}
  rec.log(0,scalar_points(summary,'median'));rec.log(1,scalar_points(saved,'saved_percent'));rec.log(2,{'parity/exact':int(out['parity'])})
  print('COLD_FAIR',task,summary,saved,flush=True);return {**out,'median':summary,'saved_percent':saved,'adoption':'pending_full_public_parity'}
 record(study,task+'-cold-prediction-fair',config,op)
print('STUDY',study,flush=True)
