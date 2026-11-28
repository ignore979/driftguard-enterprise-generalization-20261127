"""Linux child-CPU benchmark with alternating source-only controls."""
import subprocess,sys,os,json,time,resource,hashlib,shutil
raw=open('/bench-input.json','rb').read();rows=[]
shutil.copytree('/control','/tmp/source-old')
os.makedirs('/tmp/source-new')
shutil.copytree('/app/src','/tmp/source-new/src')
for name in ('harness.py','contest_submission.py'):shutil.copy2('/app/'+name,'/tmp/source-new/'+name)
for i in range(12):
 for kind in (('old','new') if i%2==0 else ('new','old')):
  root='/tmp/source-'+kind;env=dict(os.environ,PYTHONPATH=root+'/src:/opt/contest-sdk',CONTEST_MODEL_DIR='/model')
  before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter();p=subprocess.run([sys.executable,root+'/harness.py','predict'],cwd=root,env=env,input=raw,capture_output=True,timeout=30)
  after=resource.getrusage(resource.RUSAGE_CHILDREN)
  if p.returncode:raise RuntimeError(kind+' prediction child failed: '+p.stderr.decode(errors='replace')[-1000:])
  parsed=[json.loads(x) for x in p.stdout.splitlines() if x.strip()];assert len(parsed)==1
  rows.append({'rep':i,'kind':kind,'cpu_seconds':after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,'wall_seconds':time.perf_counter()-start,'output_sha256':hashlib.sha256(p.stdout).hexdigest()})
assert len({r['output_sha256'] for r in rows})==1
print(json.dumps({'rows':rows,'parity':True}))
