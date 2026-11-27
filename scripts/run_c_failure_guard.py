"""Fresh actual C near-failure classifier with engine-disjoint validation gates."""
from pathlib import Path
from datetime import UTC,datetime
import copy,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_generalization_study import checks
from run_takeover_study import metadata,record,scalar_points
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
from zhixun.contest_next_runtime import load_model
from zhixun.generalization_readout import KEY as READOUT,fit_readout
from zhixun.c_failure_guard import fit_failure_guard,enable_failure_guard,KEY
RECIPES={f'q{q:g}-s{s:g}':{'threshold':q,'strength':s} for q in (.9,.975) for s in (.25,.5)}
def clone(model,p):
    m=copy.deepcopy(model);m.meta[KEY].update(p);return enable_failure_guard(m)
def main():
    initial=load_model(ROOT/'data/C/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',initial,'C') for s in ('train','validation')];verify_split(tr,va)
    tg,vg=metadata('C','train'),metadata('C','validation');ts,vs=stages('C',rows('C','train')),stages('C',rows('C','validation'))
    assign={}
    for source in np.unique(ts):
        keys=sorted(set(tg[ts==source]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
        for i,k in enumerate(keys):assign[k]=i%5
    folds=np.array([assign[k] for k in tg])
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    cached=ROOT/'artifacts/c-study-trust-readout-20261126T141140/C-trust-train-CV'
    study=ROOT/'artifacts'/f'c-study-failure-guard-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':43,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'script_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/c_failure_guard.py'),'data':verify_inputs('C',ROOT),
      'scope':'train-only engine selection folds0/1, fresh fold4 confirmation, frozen public',
      'recipes':RECIPES,'comparison':'same confirmed C condition readout vs additional 80-tree near-failure classifier; bounded downward only',
      'selection':'freeze at most one recipe on engine folds0/1 before fold4 confirmation/public',
      'adoption_conditions':'strict main/NASA/near/long/worst source and physical condition gates, on both selection folds, fresh confirmation and public; added CPU reported',
      'sampler_control':cfg['sampler_checkpoint_path'],'hidden_fit_rows':0,'validation_fit_rows':0,'new_annotations':0,
      'cached_parent_sha256':{str(i):digest(cached/f'fold_{i}_readout.npz') for i in (0,1)}}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def select(folder,rec):
        evidence=[];passes={n:[] for n in RECIPES};scores={n:[] for n in RECIPES}
        for i in (0,1):
            mask=folds==i;fit,held=subset(tr,~mask),subset(tr,mask);assert not set(tg[mask])&set(tg[~mask])
            base=load_model(cached/f'fold_{i}_readout.npz');base.meta[READOUT].update(share=.5,up_ceiling=250.)
            ref=measured('C',base,held,tg[mask],ts[mask]);start=time.process_time();model,info=fit_failure_guard(base,fit.x,fit.y);cost=time.process_time()-start
            model.save(folder/f'fold_{i}_guard.npz');stat={}
            for n,p in RECIPES.items():
                m=clone(model,p);v=measured('C',m,held,tg[mask],ts[mask]);g=checks('C',ref,v)
                passes[n].append(g['pass']);scores[n].append(v['overall']['rmse']/ref['overall']['rmse']+.15*np.log1p(v['overall']['nasa_reference_sum']/ref['overall']['nasa_reference_sum']))
                stat[n]={'metrics':v,'gate':g};rec.log(i,scalar_points(v,f'fold_{i}/{n}'))
                print('CV',i,n,v['overall'],'PASS',g['pass'],flush=True)
            rec.log(i,{'fit_guard_cpu_seconds':cost});evidence.append({'fold':i,'reference':ref,'candidates':stat,'fit':info,'fit_cpu':cost,
                 'fit_engines':sorted(set(tg[~mask])),'held_engines':sorted(set(tg[mask]))})
        gates={n:all(p) for n,p in passes.items()};ranking=sorted(RECIPES,key=lambda n:(not gates[n],float(np.mean(scores[n]))))
        print('RANK',[(n,gates[n]) for n in ranking],flush=True)
        return {'folds':evidence,'gates':gates,'ranking':ranking}
    selected=record(study,'C-failure-engine-selection',config,select);frozen=selected['ranking'][0]
    write_json(study/'frozen_recipe.json',{'name':frozen,'parameters':RECIPES[frozen]})
    def confirm(folder,rec):
        mask=folds==4;fit,held=subset(tr,~mask),subset(tr,mask);assert not set(tg[mask])&set(tg[~mask])
        from run_generalization_study import controls
        base=controls('C',initial,fit);base=fit_readout(base,fit.x,fit.y,feature_mode='condition',target='residual',share=.5)[0]
        base.meta[READOUT]['up_ceiling']=250.
        ref=measured('C',base,held,tg[mask],ts[mask]);model,info=fit_failure_guard(base,fit.x,fit.y);model=clone(model,RECIPES[frozen]);model.save(folder/'checkpoint.npz')
        v=measured('C',model,held,tg[mask],ts[mask]);g=checks('C',ref,v)
        rec.log(0,scalar_points(ref,'parent'));rec.log(1,scalar_points(v,'candidate'));print('CONFIRM',frozen,v['overall'],'PASS',g,flush=True)
        return {'reference':ref,'candidate':v,'gate':g,'fit':info,'fit_engines':sorted(set(tg[~mask])),'held_engines':sorted(set(tg[mask]))}
    confirmation=record(study,'C-failure-fresh-engine-confirmation',{**config,'frozen':frozen},confirm)
    def public(folder,rec):
        parent=load_model(ROOT/cfg['selected_checkpoints']['C']);ref=measured('C',parent,va,vg,vs)
        start=time.process_time();model,info=fit_failure_guard(parent,tr.x,tr.y);cost=time.process_time()-start
        model=clone(model,RECIPES[frozen]);model.save(folder/'checkpoint.npz');restored=enable_failure_guard(load_model(folder/'checkpoint.npz'))
        np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x));v=measured('C',restored,va,vg,vs);g=checks('C',ref,v)
        g['checks']['training_selection']=selected['gates'][frozen];g['checks']['fresh_confirmation']=confirmation['gate']['pass'];g['pass']=all(g['checks'].values())
        rec.log(0,scalar_points(ref,'parent'));rec.log(1,{**scalar_points(v,'candidate'),'fit_guard_cpu_seconds':cost,'decision/adopted':int(g['pass'])})
        print('PUBLIC',frozen,v['overall'],'PASS',g,flush=True)
        return {'reference':ref,'candidate':v,'gate':g,'fit':info,'fit_cpu':cost,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
    record(study,'C-failure-fixed-public',{**config,'frozen':frozen},public);print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
