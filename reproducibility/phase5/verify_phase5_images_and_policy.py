from pathlib import Path
import os,sys,subprocess,json
R=Path(r'C:\Users\35062\Desktop\driftguard企业赛\开发工程');PY=R/'.venv/Scripts/python.exe';env=dict(os.environ,PYTHONPATH='src;scripts;.research-deps')
env.update(DRIFTGUARD_A_GAIN_CALIBRATION='1',DRIFTGUARD_A_CLASS_RISK_VETO='0',DRIFTGUARD_A_GROUPED_GAIN='0',DRIFTGUARD_COMPACT_POLICY_CONTEXT='1')
O=R.parent/'新实验镜像_A增益候选与资源升级_20261128'
basecp=['artifacts/a-study-sdk-20261126T144653-87f1/A-docker-fixture','artifacts/b-study-sdk-20261126T144703-0a91/B-docker-fixture','artifacts/c-study-sdk-20261126T144713-2d80/C-docker-fixture']
def run(name,args):
 p=R/'artifacts'/name
 with p.open('w',encoding='utf-8') as out:q=subprocess.run([str(PY),'-B','-X','utf8',str(R/'scripts/run_bound_network.py'),'172.19.120.216',*map(str,args)],cwd=R,env=env,stdout=out,stderr=subprocess.STDOUT)
 text=p.read_text(encoding='utf-8');print(name,'EXIT',q.returncode,'\n'+'\n'.join(text.splitlines()[-3:]),flush=True);q.check_returncode();return text
def study(text):
 line=next(x for x in text.splitlines() if x.startswith('STUDY '));p=Path(line.removeprefix('STUDY ')).resolve();p.relative_to(R/'artifacts');return p
run('phase5-control-image-parity.log',[R/'scripts/check_next_image.py',O/'保持工业预测_资源对照/build_status.json',*basecp])
text=run('phase5-control-real-compact-A.log',[R/'scripts/run_next_sdk.py','A','--rounds','10','--sampler-run',R/'artifacts/tri-c-20261127T140954-ceb4d8/run.json','--tokenizer',r'C:\Users\35062\Desktop\zhixun-project\指导\模型缓存\modelscope\models\Qwen--Qwen3.8-27B\snapshots\master'])
real_control=study(text)/'A-sampler'
text=run('phase5-grouped-linux-timeout-fixture.log',[R/'scripts/run_next_sdk.py','A','--rounds','10','--image-tag','driftguard-a-grouped-gain:20261128','--fixture-timeout-round','2'])
linux=study(text)/'A-docker-fixture';result=json.loads((linux/'result.json').read_text(encoding='utf-8'));assert len(result['rounds'])==10
a,b=result['rounds'][:2];assert a['select']=='candidate' and b['select']=='parent' and b['timeout_injected'] and b['selected_checkpoint_sha256']==a['selected_checkpoint_sha256']
assert b['sampler_call']['status']=='timeout_retained_parent';assert all(r['local_ack'] for r in result['rounds'])
run('phase5-grouped-image-parity.log',[R/'scripts/check_next_image.py',O/'A成组增益_仅供试运行/build_status.json',linux,*basecp[1:]])
receipt={'control_real_compact_A':str(real_control),'grouped_linux_fixture':str(linux),'grouped_linux_metrics':result['validation'],'grouped_selected_rounds':result['selected_rounds'],
 'timeout_simulation':{'round':2,'scope':'fixture returns a timeout-retain-parent response, not a real transport exception','confirmed_parent_hash_unchanged':True,'rounds_completed':10},
 'control_and_grouped_all_public_prediction_parity_passed':True,'rows_each':25972,'industrial_grouped_candidate_production_adopted':False}
(R/'artifacts/phase5-verification-receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False),flush=True)
