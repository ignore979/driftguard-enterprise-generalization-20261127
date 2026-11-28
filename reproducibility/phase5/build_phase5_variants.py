from pathlib import Path
import json,hashlib,shutil,subprocess,sys
R=Path(r'C:\Users\35062\Desktop\driftguard企业赛\开发工程');O=R.parent/'新实验镜像_A增益候选与资源升级_20261128';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'submission'));from validate_image_archive import validate_archive
def run(a,**kw):return subprocess.run(a,cwd=R,check=True,**kw)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
log=(R/'artifacts/phase5-full-regression.log').read_text(encoding='utf-8');assert 'Ran 207 tests' in log and log.rstrip().endswith('OK')
base='driftguard-a-gatefix:20261127';expected='sha256:0a3fc663fe9ebd4f4befed55ab73a45b42a302f61b71f8149612813f36f5d854';assert subprocess.check_output(['docker','image','inspect',base,'--format','{{.Id}}'],text=True).strip()==expected
for name,tag,group in [('保持工业预测_资源对照','driftguard-predict-efficiency:20261128',0),('A成组增益_仅供试运行','driftguard-a-grouped-gain:20261128',1)]:
 folder=O/name;folder.mkdir(exist_ok=True);C=folder/'构建上下文';C.mkdir(exist_ok=True);tar=folder/'DriftGuard_linux-amd64.tar';assert not tar.exists()
 shutil.copytree(R/'src',C/'src',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 for n in ('harness.py','contest_submission.py'):shutil.copy2(R/n,C/n)
 (C/'Dockerfile').write_text(f'''FROM {base}
ENV DRIFTGUARD_A_GAIN_CALIBRATION=1 DRIFTGUARD_A_CLASS_RISK_VETO=0 DRIFTGUARD_A_GROUPED_GAIN={group} DRIFTGUARD_A_READOUT_MEMORY=0 DRIFTGUARD_COMPACT_POLICY_CONTEXT=1
COPY src /app/src
COPY harness.py contest_submission.py /app/
''',encoding='utf-8')
 with (folder/'build.log').open('w',encoding='utf-8') as f:run(['docker','build','--network','none','--pull=false','--tag',tag,str(C)],stdout=f,stderr=subprocess.STDOUT)
 descriptor=json.loads(subprocess.check_output(['docker','run','--rm','--network','none','--read-only',tag,'describe']))
 info=json.loads(subprocess.check_output(['docker','image','inspect',tag]))[0];assert info['Os']=='linux' and info['Architecture']=='amd64' and descriptor['sdk_version']=='1.0.2' and info['Config']['User']=='65534:65534'
 run(['docker','save','--output',str(tar),tag]);valid=validate_archive(tar);valid.update(archive=str(tar),sha256=sha(tar))
 status={'mode':'docker_image_save','tag':tag,'image_tag':tag,'image_id':info['Id'],'native_linux_runtime_verified':True,'archive_validation':valid,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
  'status':'experimental_unadopted_stress_gate_failed' if group else 'runtime_efficiency_candidate_pending_benchmark','A_grouped_gain':group,
  'sampler_checkpoint_path':'trio://run_z91ft6qqutj6/sampler_weights/tri-c-20261127T140954-ceb4d8-sampler',
  'sampler_training_url':'https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/8p8bstr2','compact_policy_context':True,'hidden_score_improvement_claimed':False,
  'risk_note':'G16 public accuracy .971864952 F1 .918750119, but independent synthetic gain accuracy .979775 < .991011 baseline; do not treat as production adoption' if group else 'All predictive algorithms preserved; only imports are deferred',
  'regression_tests':207,'sdk_descriptor':descriptor,'base_image_id':expected}
 write(folder/'build_status.json',status);write(folder/'构建源码摘要.json',{p.relative_to(C).as_posix():sha(p) for p in C.rglob('*') if p.is_file()});print('BUILT',name,info['Id'],valid['sha256'],flush=True)
print('OUTPUT',O,flush=True)
