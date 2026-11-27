"""Build a separate offline Linux image and source archive, preserving the evaluated submission."""
from __future__ import annotations
import argparse
from datetime import UTC,datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'submission')]
from zhixun.data import digest,verify_inputs,write_json
from validate_image_archive import validate_archive

ORIGINAL_SHA='1c82d22acc97778d48f300b95b47026d3815d0c3be1e297b3d13de876ffe67dd'
BASE='driftguard-enterprise-next:20261124t121407232929'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('--tag',default='driftguard-enterprise-takeover:20261126')
    ap.add_argument('--config',type=Path,default=ROOT/'configs/enterprise_takeover_20261125.json')
    args=ap.parse_args()
    selected=json.loads(args.config.read_text(encoding='utf-8'))
    environment=selected.get('runtime_environment', {'DRIFTGUARD_C_RISK_READOUT':'1'})
    allowed={'DRIFTGUARD_A_GAIN_CALIBRATION','DRIFTGUARD_B_FAILURE_SAFETY','DRIFTGUARD_C_RISK_READOUT',
             'DRIFTGUARD_C_EARLY_BOUNDED','DRIFTGUARD_C_HEAD_AWARE','DRIFTGUARD_C_JOINT_REFRESH',
             'DRIFTGUARD_C_READOUT_END_ONLY','DRIFTGUARD_C_CONFIRMED_SHADOW','DRIFTGUARD_C_GENERALIZATION_READOUT','DRIFTGUARD_C_CONTROL_RISK_ENVELOPE'}
    if any(key not in allowed or value not in ('0','1') for key,value in environment.items()):
        raise ValueError('Unexpected runtime policy environment')
    env_lines=''.join(f'ENV {key}={value}\n' for key,value in sorted(environment.items()))
    out=args.output.resolve()
    if out.exists():
        raise ValueError('Use a new independent release directory')
    original=ROOT.parent/'提交材料/driftguard-next-linux-amd64.tar'
    if digest(original)!=ORIGINAL_SHA:
        raise ValueError('The evaluated original archive changed')
    data={t:verify_inputs(t,ROOT) for t in 'ABC'}
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','diff','--quiet','HEAD'],cwd=ROOT,check=True)
    out.mkdir(parents=True)
    context=out/'构建上下文'
    context.mkdir()
    shutil.copytree(ROOT/'src',context/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('harness.py','contest_submission.py'):
        shutil.copy2(ROOT.parent/'镜像构建资料'/name,context/name)
    (context/'Dockerfile').write_text(f'FROM {BASE}\n{env_lines}COPY src /app/src\nCOPY harness.py contest_submission.py /app/\n',encoding='utf-8')
    manifest={p.relative_to(context).as_posix():digest(p) for p in sorted(context.rglob('*')) if p.is_file()}
    write_json(out/'构建源码摘要.json',manifest)
    started=time.perf_counter()
    with (out/'build.log').open('w',encoding='utf-8') as log:
        subprocess.run(['docker','build','--platform','linux/amd64','--network','none','--pull=false',
                        '--provenance=false','-t',args.tag,str(context)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    image=json.loads(subprocess.check_output(['docker','image','inspect',args.tag],text=True,encoding='utf-8'))[0]
    if image['Architecture']!='amd64' or image['Os']!='linux' or image['Config']['User']!='65534:65534':
        raise ValueError('Unexpected platform or image user')
    native=subprocess.check_output(['docker','run','--rm','--read-only','--network','none','--cap-drop','ALL',
                                    '--entrypoint','python3',args.tag,'-c',
                                    "import json,lightgbm,scipy; from zhixun.contest_next_runtime import load_model; print(json.dumps({'lightgbm':lightgbm.__version__,'scipy':scipy.__version__,'runtime_imported':True}))"],text=True,encoding='utf-8')
    describe=subprocess.check_output(['docker','run','--rm','--read-only','--network','none','--cap-drop','ALL',args.tag,'describe'],text=True,encoding='utf-8')
    (out/'SDK_describe.json').write_text(describe,encoding='utf-8')
    if '1.0.2' not in describe or 'contest.harness.workspace.v2' not in describe:
        raise ValueError('Unexpected SDK contract')
    archive=out/'driftguard-takeover-linux-amd64.tar'
    subprocess.run(['docker','save','--output',str(archive),args.tag],check=True,timeout=300)
    validation=validate_archive(archive)
    status={'status':'built_pending_prediction_parity','mode':'docker_image_save','tag':args.tag,'image_id':image['Id'],
            'source_commit':commit,'build_wall_seconds':time.perf_counter()-started,'native_runtime':json.loads(native),
            'native_linux_runtime_verified':True,'archive_validation':validation,
            'evaluated_original_sha256':ORIGINAL_SHA,'evaluated_original_unchanged':digest(original)==ORIGINAL_SHA,
            'platform_evaluation_started':False,'official_data_hashes':data,'runtime_environment':environment,'selection_config':str(args.config)}
    write_json(out/'build_status.json',status)
    checkpoints={}
    for task,path in selected['selected_checkpoints'].items():
        dest=out/'固定公开验证选中模型'/task
        dest.mkdir(parents=True)
        shutil.copy2(ROOT/path,dest/'checkpoint.npz')
        checkpoints[task]={'source':path,'sha256':digest(dest/'checkpoint.npz')}
    write_json(out/'checkpoint_manifest.json',checkpoints)
    shutil.copy2(args.config,out/'Sampler与模型配置.json')
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').split('\0')
    sources={name:(ROOT/name).read_bytes() for name in tracked if name and name!='SOURCE_SHA256.json'}
    sources['provenance/EVALUATED_SOURCE_SHA256.json']=(ROOT/'SOURCE_SHA256.json').read_bytes()
    for name in ('harness.py','contest_submission.py','Dockerfile'):
        sources[name]=(context/name).read_bytes()
    import hashlib
    source_hashes={name:hashlib.sha256(payload).hexdigest() for name,payload in sources.items()}
    sources['SOURCE_SHA256.json']=(json.dumps(source_hashes,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    zip_path=out/'项目源代码_本轮独立版.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for name,payload in sorted(sources.items()):
            z.writestr(name,payload)
    with zipfile.ZipFile(zip_path) as z:
        for name,sha in source_hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=sha:
                raise ValueError('Source archive bytes differ from the source manifest')
    write_json(out/'release_manifest.json',{'status':'awaiting_prediction_parity_and_cloud_audit','source_commit':commit,
               'image_sha256':validation['sha256'],'source_zip_sha256':digest(zip_path),'source_files_verified':len(source_hashes),
               'selected_checkpoints':checkpoints,'sampler_checkpoint_path':selected['sampler_checkpoint_path'],
               'original_submission_unchanged':digest(original)==ORIGINAL_SHA,'new_hidden_or_formal_results':False})
    print('RELEASE',out,validation['sha256'],flush=True)

if __name__=='__main__':
    main()
