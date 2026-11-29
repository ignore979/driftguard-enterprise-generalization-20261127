"""Registered leave-one-bearing-out robust residual selection and frozen public check."""
from pathlib import Path
from datetime import UTC,datetime
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_takeover_study import metadata,record,scalar_points
from run_stage_calibration import aggregate
from run_generalization_study import checks
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.contest_next_runtime import load_model
from zhixun.b_monotone_readout import fit_monotone,enable_monotone
RECIPES={f'monotone-share{share}-balanced{balanced}':dict(share=share,balanced=balanced) for share in (.25,.5) for balanced in (False,True)}

def main():
    initial=load_model(ROOT/'data/B/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/B/{s}.jsonl',initial,'B') for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata('B','train'),metadata('B','validation');ts,vs=stages('B',rows('B','train')),stages('B',rows('B','validation'))
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    cached=ROOT/'artifacts/b-study-generalization-20261126T135751/B-train-CV';previous=json.loads((cached/'result.json').read_text(encoding='utf-8'))
    study=ROOT/'artifacts'/f'b-study-monotone-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'B','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/b_monotone_readout.py'),'data':verify_inputs('B',ROOT),'recipes':RECIPES,
      'scope':'leave-one-bearing-out on authorized train; cached train-only cold parents; frozen top2 public',
      'adoption_conditions':'train held overall RMSE/MAE, worst bearing, near<100 RMSE/overestimate P95, long-life gates AND unchanged public same gates',
      'sampler_control':cfg['sampler_checkpoint_path'],'new_annotations':0,'hidden_fit_rows':0,'public_fit_rows':0,
      'training_group_metadata_for_weights_only':True,'comparison':'fixed existing Sampler; confirmed safety parent versus near-guarded monotone-amplitude direct readout; nine actual held bearings; top2 frozen before public'}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def cv(folder,rec):
        pred={n:np.zeros(len(tr.y)) for n in ('reference',*RECIPES)};evidence=[]
        for i,key in enumerate(np.unique(tg)):
            mask=tg==key;fit,held=subset(tr,~mask),subset(tr,mask)
            old=previous['folds'][i];assert old['held_groups']==[key] and not set(tg[~mask])&set(tg[mask])
            p=cached/f'fold_{i}_parent.npz';base=load_model(p);pred['reference'][mask]=base.predict(held.x);fits={}
            for n,r in RECIPES.items():
                start=time.process_time();m,info=fit_monotone(base,fit.x,fit.y,tg[~mask],**r);cpu=time.process_time()-start
                pred[n][mask]=m.predict(held.x);fits[n]={'fit':info,'cpu_seconds':cpu}
                rec.log(i,{f'{n}/fit_cpu_seconds':cpu});print('CV',i,key,n,'RMSE',float(np.sqrt(np.mean((pred[n][mask]-held.y)**2))),flush=True)
            evidence.append({'fold':i,'held_bearing':key,'fit_bearings':sorted(set(tg[~mask])),'parent_sha256':digest(p),'fits':fits})
            write_json(folder/'fold_progress.json',evidence)
        stats={n:aggregate('B',p,tr,tg,ts,initial) for n,p in pred.items()};gates={n:checks('B',stats['reference'],stats[n]) for n in RECIPES}
        ranking=sorted(RECIPES,key=lambda n:(not gates[n]['pass'],stats[n]['overall']['rmse']+.2*stats[n]['stage_summary']['worst_main']))
        for i,(n,v) in enumerate(stats.items()):rec.log(50+i,scalar_points(v,n))
        np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,**pred);print('RANK',[(n,gates[n]['pass'],stats[n]['overall']['rmse']) for n in ranking],flush=True)
        return {'metrics':stats,'gates':gates,'ranking':ranking,'folds':evidence}
    selected=record(study,'B-monotone-device-training-CV',config,cv);frozen=selected['ranking'][:2];write_json(study/'frozen_recipes.json',frozen)
    for n in frozen:
        def public(folder,rec,n=n):
            base=load_model(ROOT/cfg['selected_checkpoints']['B']);ref=measured('B',base,va,vg,vs)
            model,info=fit_monotone(base,tr.x,tr.y,tg,**RECIPES[n]);model.save(folder/'checkpoint.npz');restored=enable_monotone(load_model(folder/'checkpoint.npz'))
            np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x));v=measured('B',restored,va,vg,vs);g=checks('B',ref,v)
            g['checks']['device_holdout']=selected['gates'][n]['pass'];g['pass']=all(g['checks'].values())
            rec.log(0,scalar_points(ref,'published'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])})
            print('PUBLIC',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'B-'+n,{**config,'recipe':n,'parameters':RECIPES[n]},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
