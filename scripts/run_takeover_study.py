"""Registered, paired CPU studies on authorized data; never replaces submitted artifacts."""
from __future__ import annotations

import argparse
import copy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.research-deps')]
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BASELINE_CPU_THREADS'):
    os.environ[key] = '1'

import numpy as np
from zhixun.b_round_model import continue_b, measure_b
from zhixun.bearing_study import bearing_metrics, load_bearings
from zhixun.bearing_swanlab import PROJECT, WORKSPACE, connect, publish_run
from zhixun.c_model import c_metrics
from zhixun.c_round_model import continue_c
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.contest_next_runtime import load_model
from zhixun.data import digest, load_dataset, verify_inputs, verify_split, write_json
from zhixun.metrics import classification_metrics
from zhixun.tracking import Recorder
from zhixun.vendor.model import Model

CURRENT = {
    'A': 'a-study-sdk-20261124T122451-75a3/A-docker-fixture/checkpoint.npz',
    'B': 'b-study-sdk-20261124T122452-e725/B-docker-fixture/checkpoint.npz',
    'C': 'c-study-sdk-20261124T122504-6cbe/C-docker-fixture/checkpoint.npz',
}
B_RECIPES = {'reference': dict(step=1., penalty=.015, multiplier=4.),
             'shrink-half': dict(step=.5, penalty=.015, multiplier=4.),
             'regularized-tail': dict(step=.75, penalty=.06, multiplier=8.)}
GATES = {
    'A': 'macro_f1 strictly higher; accuracy and every previously positive recall nondecreasing to positive',
    'B': 'rmse strictly lower; mae, worst bearing RMSE, near-failure RMSE and positive-error P95 nonincreasing; device-holdout gate also required',
    'C': 'rmse strictly lower; mae, NASA sum, near<50 RMSE and positive-error P95 nonincreasing',
}


def metadata(task, split):
    rows = [json.loads(s) for s in (ROOT / f'data/{task}/{split}.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    if task == 'A':
        return np.array([str(r['meta']['source_batch']) for r in rows])
    if task == 'B':
        return np.array([str(r['meta']['bearing']) for r in rows])
    return np.array([f"{r['meta']['source_subset']}/{r['meta']['unit']}" for r in rows])


def scalar_points(value, prefix=''):
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(scalar_points(v, f'{prefix}/{k}' if prefix else str(k)))
    elif isinstance(value, (int, float, np.number)) and math.isfinite(float(value)):
        out[prefix] = float(value)
    return out


def evaluate(task, model, data, groups):
    p = model.predict(data.x)
    if task == 'A':
        overall, details = classification_metrics(p, data.y, model.meta['classes'])
        return {'overall': overall, 'classes': details, 'batches': {
            g: classification_metrics(p[groups == g], data.y[groups == g], model.meta['classes'])[0]
            for g in np.unique(groups)}}
    if task == 'B':
        return {**measure_b(p, data.y), 'device': bearing_metrics(p, data.y, groups)}
    # Conditions are derived from actual input settings, not metadata or labels at inference.
    from zhixun.c_round_model import OPERATING_SETTING
    regimes = np.rint(data.x[:, model.meta['paths'].index(OPERATING_SETTING)]).astype(int)
    return {'overall': c_metrics(p, data.y), 'near': c_metrics(p[data.y < 50], data.y[data.y < 50]),
            'lifetime': {f'{lo}-{hi}': c_metrics(p[(data.y >= lo) & (data.y < hi)], data.y[(data.y >= lo) & (data.y < hi)])
                         for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 10000))
                         if np.any((data.y >= lo) & (data.y < hi))},
            'conditions': {str(g): c_metrics(p[regimes == g], data.y[regimes == g]) for g in np.unique(regimes)},
            'conditions_near': {str(g): c_metrics(p[(regimes == g) & (data.y < 50)], data.y[(regimes == g) & (data.y < 50)])
                                for g in np.unique(regimes) if np.any((regimes == g) & (data.y < 50))}}


def gate(task, before, after):
    checks = {}
    a, b = before['overall'], after['overall']
    if task == 'A':
        checks.update(macro_f1=b['macro_f1'] > a['macro_f1'] + 1e-12, accuracy=b['accuracy'] >= a['accuracy'])
        for k, v in before['classes'].items():
            if isinstance(v, dict) and v.get('recall', 0) > 0:
                checks[f'recall_positive/{k}'] = after['classes'][k]['recall'] > 0
    else:
        checks.update(rmse=b['rmse'] < a['rmse'] - 1e-9, mae=b['mae'] <= a['mae'] + 1e-9)
        near = 'near_failure' if task == 'B' else 'near'
        for k in ('rmse', 'overestimate_p95'):
            checks[f'near/{k}'] = after[near][k] <= before[near][k] + 1e-9
        if task == 'B':
            checks['worst_bearing_rmse'] = after['device']['bearing_worst_rmse'] <= before['device']['bearing_worst_rmse'] + 1e-9
        else:
            checks['nasa'] = b['nasa_reference_sum'] <= a['nasa_reference_sum']
    return {'pass': all(checks.values()), 'checks': checks}


def record(study, name, config, operation):
    folder = study / name
    folder.mkdir()
    write_json(folder / 'registration.json', config)
    rec = Recorder(folder, config, mode='offline', project=PROJECT, workspace=WORKSPACE)
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    try:
        result = operation(folder, rec)
        result['status'] = 'completed'
    except BaseException as exc:
        result = {'status': 'interrupted', 'error_type': type(exc).__name__}
        raise
    finally:
        result['resources'] = {'cpu_seconds': time.process_time()-start_cpu, 'wall_seconds': time.perf_counter()-start_wall,
                               'industrial_tokens': 0, 'new_annotation_rows': 0}
        rec.log(999, {**scalar_points(result['resources'], 'resources'), 'execution/completed': int(result['status'] == 'completed')})
        rec.finish(failed=result['status'] != 'completed')
        write_json(folder / 'result.json', result)
        if os.environ.get('DRIFTGUARD_DEFER_SWANLAB_SYNC') == '1':
            receipt={'status':'sync_pending','cloud_record_verified':False,'reason':'batch_sync_after_full_study'}
            write_json(folder/'sync_pending.json',receipt)
        else:
            try:
                sync = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(Path(__file__)), '--sync', str(folder)],
                                      cwd=ROOT, capture_output=True, encoding='utf-8', timeout=165)
                if sync.returncode:
                    raise RuntimeError('Sync subprocess failed; original journal retained')
                receipt = json.loads((folder / 'swanlab_publication.json').read_text(encoding='utf-8'))
            except Exception as exc:
                receipt = {'status': 'sync_pending', 'failure': type(exc).__name__, 'cloud_record_verified': False}
                write_json(folder / 'sync_pending.json', receipt)
        print('RECORD', name, receipt.get('status'), receipt.get('cloud_url', ''), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task', choices=list('ABC'))
    ap.add_argument('--phase', choices=('baseline', 'candidates'), default='baseline')
    args = ap.parse_args()
    task = args.task
    inputs = verify_inputs(task, ROOT)
    official = load_model(ROOT / f'data/{task}/checkpoint.npz')
    current_file = ROOT / 'artifacts' / CURRENT[task]
    current = load_model(current_file)
    tr, va = [load_dataset(ROOT / f'data/{task}/{s}.jsonl', official, task) for s in ('train', 'validation')]
    verify_split(tr, va)
    groups, val_groups = metadata(task, 'train'), metadata(task, 'validation')
    study = ROOT / 'artifacts' / f'{task.lower()}-study-takeover-{args.phase}-{datetime.now(UTC):%Y%m%dT%H%M%S}'
    study.mkdir()
    config = {'task': task, 'phase': args.phase, 'seed': 42, 'data': inputs, 'train_rows': len(tr.y), 'validation_rows': len(va.y),
              'scope': 'local_fixed_authorized_public_validation', 'public_used_for_fitting': False,
              'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'source_sha256': digest(Path(__file__)), 'b_source_sha256': digest(ROOT / 'src/zhixun/b_round_model.py'),
              'current_checkpoint': CURRENT[task], 'current_sha256': digest(current_file), 'adoption_conditions': GATES[task],
              'sampler_control': 'fixed_existing_Sampler_weights_no_policy_changes_during_industrial_comparison',
              'b_recipes': B_RECIPES if task == 'B' else {}}
    write_json(study / 'registration.json', config)
    print('STUDY', study, flush=True)
    reference = evaluate(task, current, va, val_groups)

    def baseline(folder, rec):
        results = {}
        for step, (role, model) in enumerate((('official_start', official), ('current_evaluated_lineage', current))):
            t = time.process_time()
            results[role] = evaluate(task, model, va, val_groups)
            rec.log(step, {**scalar_points(results[role], role), f'{role}/inference_cpu_seconds': time.process_time()-t})
        write_json(folder / 'panel_ids.json', va.ids)
        print('PAIRED_BASELINE', task, {r: s['overall'] for r, s in results.items()}, flush=True)
        return results

    if args.phase == 'baseline':
        record(study, f'{task}-official-vs-current', config, baseline)
        return

    if task == 'B':
        # Fold-specific parents prevent the official all-training parent leaking held device labels.
        def device_study(folder, rec):
            predictions = {k: np.empty_like(tr.y) for k in ('fold_parent', *B_RECIPES)}
            folds = []
            for i, g in enumerate(np.unique(groups)):
                held = groups == g
                base = Model('regression', official.meta['paths'], [], tr.x[~held], tr.y[~held],
                             hidden=24, seed=42, learning_rate=.003, batch_size=128)
                base.meta.update(profile='B', target_unit='minutes')
                base.fit(tr.x[~held], tr.y[~held], 15)
                predictions['fold_parent'][held] = base.predict(tr.x[held])
                fold = {'device': g, 'held_rows': int(held.sum()), 'fit_devices': sorted(set(groups[~held])), 'recipes': {}}
                for name, recipe in B_RECIPES.items():
                    proposed, losses, audit = continue_b(base, tr.x[~held], tr.y[~held], **recipe)
                    predictions[name][held] = proposed.predict(tr.x[held])
                    fold['recipes'][name] = {'metrics': measure_b(predictions[name][held], tr.y[held]), 'fit': audit, 'losses': losses}
                    rec.log(i, scalar_points(fold['recipes'][name]['metrics'], f'{name}/{g}'))
                folds.append(fold)
                write_json(folder / 'folds.json', folds)
                print('B_DEVICE', g, int(held.sum()), flush=True)
            aggregate = {name: {**measure_b(p, tr.y), 'device': bearing_metrics(p, tr.y, groups)} for name, p in predictions.items()}
            gates = {name: gate('B', aggregate['reference'], stats) for name, stats in aggregate.items() if name not in ('fold_parent', 'reference')}
            rec.log(20, scalar_points(aggregate, 'device_holdout'))
            np.savez_compressed(folder / 'oof_predictions.npz', y=tr.y, devices=groups, **predictions)
            return {'scope': 'training_leave_one_bearing_out_fresh_fold_parents', 'metrics': aggregate, 'gates_vs_reference': gates, 'folds': folds}
        device = record(study, 'B-device-holdout', {**config, 'scope': 'training_leave_one_bearing_out_fresh_fold_parents'}, device_study)
        recipes = [(k, v) for k, v in B_RECIPES.items() if k != 'reference']
    elif task == 'C':
        recipes = [('risk-readout', {}), ('tail-adam1', {})]
    else:
        recipes = [('class-balanced-adam1', {'cw_power': .5}), ('class-balanced-adam3', {'cw_power': 1.5})]

    for name, recipe in recipes:
        def candidate(folder, rec, name=name, recipe=recipe):
            if task == 'B':
                proposed, losses, audit = continue_b(current, tr.x, tr.y, **recipe)
            elif task == 'C' and name == 'tail-adam1':
                proposed, losses, audit = continue_c(current, tr.x, tr.y, epochs=1, learning_rate=.0001, strategy='tail')
            elif task == 'C':
                proposed = copy.deepcopy(current)
                audit = risk_calibrate(proposed, tr.x, tr.y, deadline=time.monotonic()+120)
                losses = []
            else:
                proposed = copy.deepcopy(current)
                proposed.meta['learning_rate'] = .0002
                losses = proposed.fit(tr.x, tr.y, 1 if name.endswith('1') else 3, **recipe)
                audit = {'epochs': len(losses), 'learning_rate': .0002, **recipe}
            proposed.save(folder / 'checkpoint.npz')
            restored = load_model(folder / 'checkpoint.npz')
            np.testing.assert_array_equal(proposed.predict(va.x), restored.predict(va.x))
            measured = evaluate(task, restored, va, val_groups)
            checks = gate(task, reference, measured)
            if task == 'B':
                checks['device_holdout_gate'] = device['gates_vs_reference'][name]['pass']
                checks['pass'] = checks['pass'] and checks['device_holdout_gate']
            rec.log(0, scalar_points(reference, 'parent'))
            rec.log(1, {**scalar_points(measured, 'candidate'), 'decision/adopted': int(checks['pass'])})
            print('CANDIDATE', task, name, measured['overall'], checks, flush=True)
            return {'parent': reference, 'candidate': measured, 'adoption': checks, 'fit': audit, 'losses': losses,
                    'checkpoint_sha256': digest(folder / 'checkpoint.npz'), 'selected': 'candidate' if checks['pass'] else 'parent'}
        record(study, f'{task}-{name}', {**config, 'recipe_name': name, 'recipe': recipe}, candidate)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--sync':
        folder = Path(sys.argv[2]).resolve()
        folder.relative_to(ROOT / 'artifacts')
        config = json.loads((folder / 'registration.json').read_text(encoding='utf-8'))
        receipt = publish_run(ROOT, folder, config, connect())
        print(json.dumps(receipt, ensure_ascii=False))
        raise SystemExit(int(not receipt['cloud_record_verified']))
    main()
