"""Train-only engine selection of smaller C readouts, with a fresh confirmation set."""
from pathlib import Path
from datetime import UTC,datetime
import copy,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_generalization_study import controls
from run_takeover_study import metadata,record,scalar_points
from zhixun.contest_next_runtime import load_model
from zhixun.generalization_readout import fit_readout,enable_readout,KEY,base_predict
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
RECIPES={'trees80-leaf160':dict(trees=80,min_leaf=160),'trees120-leaf160':dict(trees=120,min_leaf=160),
         'trees160-leaf240':dict(trees=160,min_leaf=240),'trees120-leaf320':dict(trees=120,min_leaf=320)}
def build(base,fit,params):
    start=time.process_time();m,info=fit_readout(base,fit.x,fit.y,feature_mode='condition',target='residual',share=.5,**params)
    m.meta[KEY]['up_ceiling']=250.;m.meta[KEY]['construction_stage']='final_with_control'
    return m,info,time.process_time()-start
def gate(a,b,cost_a,cost_b):
    checks={
      'rmse_within_two_per_mille':b['overall']['rmse']<=a['overall']['rmse']*1.002,
      'mae_within_two_per_mille':b['overall']['mae']<=a['overall']['mae']*1.002,
      'NASA_not_worse':b['overall']['nasa_reference_sum']<=a['overall']['nasa_reference_sum'],
      'near_rmse_not_worse':b['near']['rmse']<=a['near']['rmse'],
      'near_overestimate_P95_not_worse':b['near']['overestimate_p95']<=a['near']['overestimate_p95'],
      'worst_source_within_half_percent':b['stage_summary']['worst_main']<=a['stage_summary']['worst_main']*1.005,
      'long_life_rmse_within_two_per_mille':b['lifetime']['200-10000']['rmse']<=a['lifetime']['200-10000']['rmse']*1.002,
      'fit_CPU_reduced_20pct':cost_b<=cost_a*.8}
    return {'pass':all(checks.values()),'checks':checks,'quality_budget':'RMSE/MAE 0.2%; NASA/near strict; no platform improvement claimed'}
def main():
    official=load_model(ROOT/'data/C/checkpoint.npz')
    tr,va=[load_dataset(ROOT/f'data/C/{s}.jsonl',official,'C') for s in ('train','validation')];verify_split(tr,va)
    raw=rows('C','train');tg,vg=metadata('C','train'),metadata('C','validation');ts,vs=stages('C',raw),stages('C',rows('C','validation'))
    assign={}
    for source in np.unique(ts):
        keys=sorted(set(tg[ts==source]),key=lambda k:hashlib.sha256(('DG-generalization-20261126/'+k).encode()).digest())
        for i,k in enumerate(keys):assign[k]=i%5
    folds=np.array([assign[k] for k in tg])
    cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    parents=ROOT/'artifacts/c-study-generalization-20261126T140131/C-train-CV'
    study=ROOT/'artifacts'/f'c-study-efficient-recovery-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'source_sha256':digest(Path(__file__)),'model_sha256':digest(ROOT/'src/zhixun/generalization_readout.py'),
      'data':verify_inputs('C',ROOT),'recipes':RECIPES,'sampler_control':cfg['sampler_checkpoint_path'],
      'selection':'cached train-only engine folds 0/1; freeze one; fresh engine fold3 confirmation then unchanged public',
      'parent_reuse_provenance':{str(i):{'path':str(parents/f'fold_{i}_parent.npz'),'sha256':digest(parents/f'fold_{i}_parent.npz')} for i in (0,1)},
      'adoption_conditions':'same-parent 240-tree control: RMSE/MAE within 0.2%, NASA/near strict nonregression, worst source within 0.5%, fit CPU -20%; all selection folds and fresh confirmation and public',
      'validation_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'fresh_confirmation_fold_used_for_ranking':False}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    def selection(folder,rec):
        evidence=[];scores={n:[] for n in RECIPES};passes={n:[] for n in RECIPES}
        for i in (0,1):
            mask=folds==i;fit,held=subset(tr,~mask),subset(tr,mask)
            assert not set(tg[mask])&set(tg[~mask])
            base=load_model(parents/f'fold_{i}_parent.npz')
            reference,_,cpu=build(base,fit,dict(trees=240,min_leaf=100));ref=measured('C',reference,held,tg[mask],ts[mask]);stat={}
            rec.log(i,scalar_points(ref,f'fold_{i}/control'));rec.log(i,{f'fold_{i}/control_fit_cpu':cpu})
            for n,p in RECIPES.items():
                m,info,cost=build(base,fit,p);v=measured('C',m,held,tg[mask],ts[mask]);g=gate(ref,v,cpu,cost)
                stat[n]={'metrics':v,'fit':info,'cpu_seconds':cost,'gate':g};passes[n].append(g['pass'])
                scores[n].append(v['overall']['rmse']/ref['overall']['rmse']+.15*np.log1p(v['overall']['nasa_reference_sum']/ref['overall']['nasa_reference_sum'])+.02*cost/cpu)
                rec.log(i,{**scalar_points(v,f'fold_{i}/{n}'),f'fold_{i}/{n}/fit_cpu':cost})
                print('CV',i,n,'RMSE',round(v['overall']['rmse'],5),'CPU',round(cost,3),'/',round(cpu,3),'PASS',g['pass'],flush=True)
            evidence.append({'fold':i,'fit_engines':sorted(set(tg[~mask])),'held_engines':sorted(set(tg[mask])),
                             'reference':ref,'reference_fit_cpu':cpu,'candidates':stat})
            write_json(folder/'fold_progress.json',evidence)
        gates={n:all(v) for n,v in passes.items()};ranking=sorted(RECIPES,key=lambda n:(not gates[n],float(np.mean(scores[n]))))
        print('RANK',[(n,gates[n]) for n in ranking],flush=True)
        return {'folds':evidence,'gates':gates,'ranking':ranking,'scores':{n:float(np.mean(v)) for n,v in scores.items()}}
    result=record(study,'C-efficient-engine-selection',config,selection)
    frozen=result['ranking'][0];write_json(study/'frozen_recipe.json',{'name':frozen,'parameters':RECIPES[frozen]})
    def confirm(folder,rec):
        mask=folds==3;fit,held=subset(tr,~mask),subset(tr,mask)
        assert not set(tg[mask])&set(tg[~mask])
        base=controls('C',official,fit);base.save(folder/'parent.npz')
        reference,_,cpu=build(base,fit,dict(trees=240,min_leaf=100));candidate,info,cost=build(base,fit,RECIPES[frozen])
        ref=measured('C',reference,held,tg[mask],ts[mask]);v=measured('C',candidate,held,tg[mask],ts[mask]);g=gate(ref,v,cpu,cost)
        rec.log(0,scalar_points(ref,'control'));rec.log(1,{**scalar_points(v,'candidate'),'fit_cpu_control':cpu,'fit_cpu_candidate':cost})
        print('FRESH_CONFIRM',frozen,v['overall'],'PASS',g,flush=True)
        return {'reference':ref,'candidate':v,'gate':g,'reference_fit_cpu':cpu,'candidate_fit_cpu':cost,
                'fit_engines':sorted(set(tg[~mask])),'held_engines':sorted(set(tg[mask]))}
    confirmation=record(study,'C-efficient-fresh-engine-confirmation',{**config,'frozen':frozen},confirm)
    def public(folder,rec):
        deployed=load_model(ROOT/cfg['selected_checkpoints']['C']);base=copy.deepcopy(deployed)
        base.meta.pop(KEY);del base.generalization_booster
        from zhixun.c_boost_runtime import enable_bounded_boost
        from zhixun.vendor.model import Model
        base.__class__=Model;enable_bounded_boost(base)
        reference,_,cpu=build(base,tr,dict(trees=240,min_leaf=100));candidate,info,cost=build(base,tr,RECIPES[frozen])
        np.testing.assert_allclose(reference.predict(va.x),deployed.predict(va.x),atol=1e-8,rtol=1e-10)
        candidate.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz')
        np.testing.assert_array_equal(restored.predict(va.x),candidate.predict(va.x))
        ref=measured('C',deployed,va,vg,vs);v=measured('C',restored,va,vg,vs);g=gate(ref,v,cpu,cost)
        g['checks']['selection_pass']=result['gates'][frozen];g['checks']['fresh_confirmation_pass']=confirmation['gate']['pass'];g['pass']=all(g['checks'].values())
        rec.log(0,scalar_points(ref,'published'));rec.log(1,{**scalar_points(v,'candidate'),'fit_cpu_control':cpu,'fit_cpu_candidate':cost,'decision/adopted':int(g['pass'])})
        print('PUBLIC',frozen,v['overall'],'PASS',g,flush=True)
        return {'reference':ref,'candidate':v,'gate':g,'reference_fit_cpu':cpu,'candidate_fit_cpu':cost,'checkpoint_sha256':digest(folder/'checkpoint.npz'),'selected':'candidate' if g['pass'] else 'parent'}
    record(study,'C-efficient-fixed-public',{**config,'frozen':frozen},public)
    print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
