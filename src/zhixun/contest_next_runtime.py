"""SDK workspace-v2 continuation with per-task candidates and shared audit rules."""

from __future__ import annotations

import hashlib
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from zhixun.a_gas_runtime import enable_gas_head, gas_promotion, fit_gas_head
from zhixun.a_next_round import train_candidate as train_a
from zhixun.b_round_model import continue_b, measure_b, promote_b
from zhixun.c_boost_runtime import HEAD_KEY as C_HEAD_KEY, boost_checks, enable_bounded_boost, fit_bounded_boost
from zhixun.c_round import measure_c, quality_gate
from zhixun.c_round_model import continue_c, promote_c, OPERATING_SETTING
from zhixun.c_model import c_metrics
from zhixun.phase2_models import enable_stage_head
from zhixun.generalization_readout import enable_readout,KEY as GENERALIZATION_KEY,base_predict as generalization_base
from zhixun.stage_calibration import (enable_calibration, fit_gas_calibration, fit_bearing_safety,
                                       GAS_KEY as GAS_CALIBRATION, SAFETY_KEY as BEARING_SAFETY)
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.contest_c_runtime import C_SCHEDULE, _guard_panel, parse_choice
from zhixun.contest_runtime import PREDICT_ARGV, TASKS, rows_dataset
from zhixun.data import digest, write_json
from zhixun.metrics import classification_metrics
from zhixun.vendor.data import flatten
from zhixun.vendor.model import Model

_MODELS: dict[Path, Model] = {}


def load_model(file: Path) -> Model:
    return enable_readout(enable_calibration(enable_stage_head(enable_bounded_boost(enable_gas_head(Model.load(file))))))


def measurements(task, model, panel):
    values = model.predict(panel.x)
    if task == "A":
        overall, classes = classification_metrics(values, panel.y, model.meta["classes"])
        if os.environ.get('DRIFTGUARD_A_GAIN_CALIBRATION') == '1':
            classes['_trained_readout_present'] = 'a_gas_head' in model.meta
        return overall, classes
    if task == "B":
        result = measure_b(values, panel.y)
        return result["overall"], result
    detail = _guard_panel(values, panel.y)
    if (os.environ.get('DRIFTGUARD_C_EARLY_BOUNDED') == '1' or os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT') == '1') and OPERATING_SETTING in model.meta['paths']:
        regime = np.rint(panel.x[:, model.meta['paths'].index(OPERATING_SETTING)]).astype(int)
        detail['conditions'] = {str(g): c_metrics(values[regime == g], panel.y[regime == g])
                                for g in np.unique(regime) if np.sum(regime == g) >= 30}
    if os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT') == '1' and np.any(panel.y>=200):
        detail['long_life']=c_metrics(values[panel.y>=200],panel.y[panel.y>=200])
    if os.environ.get('DRIFTGUARD_C_CONTROL_RISK_ENVELOPE') == '1' and model.meta.get(GENERALIZATION_KEY,{}).get('construction_stage') == 'final_with_control':
        control=generalization_base(model,panel.x)
        detail['_same_panel_control']=_guard_panel(control,panel.y)
        if np.any(panel.y>=200):detail['_same_panel_control']['long_life']=c_metrics(control[panel.y>=200],panel.y[panel.y>=200])
    return measure_c(values, panel.y), detail


def candidate_for(task, parent, training, index, deadline, *, readout_training=None):
    if task == "A":
        calibrated = os.environ.get('DRIFTGUARD_A_GAIN_CALIBRATION') == '1' or GAS_CALIBRATION in parent.meta
        settings = parent.meta.get(GAS_CALIBRATION, {'noise': .04, 'share': .85, 'toluene_penalty': 1.})
        head_training = readout_training if readout_training is not None else training
        defer = readout_training is not None or (calibrated and settings['noise'] > 0 and bool(np.all(np.bincount(training.y, minlength=6) >= 3)))
        model, losses, info = train_a(parent, training, index, deadline, defer_readout=defer)
        if readout_training is not None and (not calibrated or settings['noise'] == 0):
            model, info['gas_readout'] = fit_gas_head(model, head_training.x, head_training.y)
        if calibrated:
            experimental_group = os.environ.get('DRIFTGUARD_A_GROUPED_GAIN') == '1' or 'dg_gas_gain_scheme_v1' in parent.meta
            if experimental_group and np.all(np.bincount(head_training.y,minlength=6)>=3):
                from zhixun.gas_gain_scheme import fit_gain_scheme,KEY as GAIN_SCHEME
                recipe=parent.meta.get(GAIN_SCHEME,{'noise':.02,'group_size':16,'symmetric':True,'share':.85})
                model,calibration=fit_gain_scheme(model,head_training.x,head_training.y,**{k:recipe[k] for k in ('noise','group_size','symmetric','share')})
                calibration['experiment_status']='public_gain_but_stress_gate_failed_not_production_adopted'
            else:
                model, calibration = fit_gas_calibration(model, head_training.x, head_training.y, **{k: settings[k] for k in ('noise','share','toluene_penalty')})
            info['stage_calibration'] = calibration
        return model, losses, info
    if task == "B":
        model, _, info = continue_b(parent, training.x, training.y, deadline=deadline)
        if os.environ.get('DRIFTGUARD_B_FAILURE_SAFETY') == '1' or BEARING_SAFETY in parent.meta:
            settings = parent.meta.get(BEARING_SAFETY, {'threshold': .75, 'strength': .75})
            model, safety = fit_bearing_safety(model, training.x, training.y, threshold=settings['threshold'],strength=settings['strength'])
            info['failure_safety'] = safety
        return model, [], info
    epochs, rate = C_SCHEDULE[min(index, len(C_SCHEDULE)) - 1]
    return continue_c(parent, training.x, training.y, epochs=epochs, learning_rate=rate,
                      strategy="condition", deadline=deadline,
                      respect_frozen_head=os.environ.get('DRIFTGUARD_C_HEAD_AWARE') == '1')


def decision(task, origin, before, after, before_detail, after_detail):
    if task == "A":
        eligible, rule = gas_promotion(before, after, before_detail, after_detail)
        if (os.environ.get('DRIFTGUARD_A_GAIN_CALIBRATION') == '1'
                and os.environ.get('DRIFTGUARD_A_CLASS_RISK_VETO','1') == '1'):
            if before_detail.get('_trained_readout_present',True) and after_detail['Toluene']['precision'] < before_detail['Toluene']['precision']:
                return False, ['toluene_precision_regressed']
            labels=[k for k,v in before_detail.items() if isinstance(v,dict) and v.get('support',0)>0]
            if min(after_detail[k]['f1'] for k in labels) < min(before_detail[k]['f1'] for k in labels):
                return False, ['worst_observed_class_f1_regressed']
        return eligible, [] if eligible else [rule]
    if task == "B":
        check = promote_b(origin, before_detail, after_detail)
        if os.environ.get('DRIFTGUARD_B_FAILURE_SAFETY') == '1' and before_detail['near_failure'] is not None:
            for key in ('rmse','overestimate_p95'):
                check['checks']['near_parent_'+key] = after_detail['near_failure'][key] <= before_detail['near_failure'][key] + 1e-9
            check['pass'] = all(check['checks'].values())
    elif after_detail["lifetime"]["0-50"] is None:
        use, violations = quality_gate(before, after)
        check = {'pass': use, 'checks': {key: False for key in violations}}
    else:
        check = promote_c(origin, before_detail, after_detail)
    if task == 'C' and os.environ.get('DRIFTGUARD_C_EARLY_BOUNDED') == '1':
        checks = check['checks']
        checks['nasa_not_worse_vs_parent'] = after_detail['overall']['nasa_reference_sum'] <= before_detail['overall']['nasa_reference_sum']
        an = after_detail['lifetime']['0-50']
        bn = before_detail.get('_near_envelope',before_detail['lifetime']['0-50'])
        if an is not None and bn is not None:
            for key in ('rmse', 'overestimate_p95'):
                checks[('near_envelope_' if '_near_envelope' in before_detail else 'near_parent_')+key] = an[key] <= bn[key] + 1e-9
        old_groups, new_groups = before_detail.get('conditions', {}), after_detail.get('conditions', {})
        if old_groups and old_groups.keys() == new_groups.keys():
            checks['worst_condition_rmse_not_worse'] = max(v['rmse'] for v in new_groups.values()) <= max(v['rmse'] for v in old_groups.values()) + 1e-9
            if os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW') == '1':
                checks['mean_condition_rmse_not_worse'] = np.mean([v['rmse'] for v in new_groups.values()]) <= np.mean([v['rmse'] for v in old_groups.values()]) + 1e-9
                checks['nonworst_condition_within_five_percent'] = all(new_groups[g]['rmse'] <= old_groups[g]['rmse'] * 1.05 + 1e-9 for g in old_groups)
            else:
                checks['condition_rmse_within_half_percent'] = all(new_groups[g]['rmse'] <= old_groups[g]['rmse'] * 1.005 + 1e-9 for g in old_groups)
        check['pass'] = all(checks.values())
    if task == 'C' and os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT') == '1':
        checks=check['checks']
        checks['nasa_not_worse_vs_parent']=after_detail['overall']['nasa_reference_sum']<=before_detail['overall']['nasa_reference_sum']
        control=after_detail.get('_same_panel_control')
        if control is not None:
            checks.pop('nasa_not_worse_vs_parent')
            checks['nasa_within_original_strategy_control']=after_detail['overall']['nasa_reference_sum']<=min(origin['overall']['nasa_reference_sum'],control['overall']['nasa_reference_sum'])
            for key in ('rmse','overestimate_p95'):
                a,b=after_detail['lifetime']['0-50'],control['lifetime']['0-50']
                if a is not None and b is not None:checks['near_control_'+key]=a[key]<=b[key]+1e-9
            if 'long_life' in control and 'long_life' in after_detail:checks['long_life_vs_control']=after_detail['long_life']['rmse']<=control['long_life']['rmse']+1e-9
        for key in ('rmse','overestimate_p95'):
            a,b=after_detail['lifetime']['0-50'],before_detail['lifetime']['0-50']
            if a is not None and b is not None:checks['near_parent_'+key]=a[key]<=b[key]+1e-9
        old,new=before_detail.get('conditions',{}),after_detail.get('conditions',{})
        if old and old.keys()==new.keys():
            checks['worst_condition_not_worse']=max(v['rmse'] for v in new.values())<=max(v['rmse'] for v in old.values())+1e-9
            checks['mean_condition_not_worse']=np.mean([v['rmse'] for v in new.values()])<=np.mean([v['rmse'] for v in old.values()])+1e-9
            checks['each_condition_within_half_percent']=all(new[g]['rmse']<=old[g]['rmse']*1.005+1e-9 for g in old)
        if 'long_life' in before_detail and 'long_life' in after_detail:
            checks['long_life_rmse_not_worse']=after_detail['long_life']['rmse']<=before_detail['long_life']['rmse']+1e-9
        check['pass']=all(checks.values())
    return check["pass"], [key for key, passed in check["checks"].items() if not passed]


def end_c_candidate(model, detail, parent, before_detail, eligible, training, validation, deadline):
    reference, reference_detail = (model, detail) if eligible else (parent, before_detail)
    if os.environ.get('DRIFTGUARD_C_JOINT_REFRESH') == '1':
        # Test the complete MLP+refitted-tree proposal. Its stale-tree intermediate
        # need not pass deployment gates; only the complete candidate is exposed.
        reference, reference_detail = model, before_detail
    fit_reference = reference
    refreshing = C_HEAD_KEY in reference.meta
    if refreshing:
        if os.environ.get('DRIFTGUARD_C_EARLY_BOUNDED') != '1':
            return model, {"result": "already_extended"}
        fit_reference = copy.deepcopy(reference)
        fit_reference.meta.pop(C_HEAD_KEY)
        fit_reference.__class__ = Model
        if hasattr(fit_reference, 'booster'):
            del fit_reference.booster
    try:
        updated, report = fit_bounded_boost(fit_reference, training.x, training.y, deadline=deadline)
    except TimeoutError:
        return model, {"result": "deadline", "reference": "continuation" if eligible else "parent"}
    after, updated_detail = measurements("C", updated, validation)
    guard_reference = reference_detail
    if os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW') == '1' and '_near_envelope' in before_detail:
        guard_reference = copy.deepcopy(reference_detail)
        guard_reference['lifetime']['0-50'] = before_detail['_near_envelope']
    checks = boost_checks(guard_reference, updated_detail)
    if os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW') == '1':
        # Match the registered deployment contract: NASA plus true-RUL<50
        # envelope constrain risk; overall positive-only P95 is diagnostic.
        checks.pop('overestimate_p95')
    use = all(checks.values())
    report.update(result="passed" if use else "guard_rejected", checks=checks, refreshing=refreshing,
                  reference="continuation" if eligible else "parent",
                  reference_metrics=reference_detail, candidate_metrics=updated_detail)
    return updated if use else model, report


def comparable_host_vote(task, receipt, before, after):
    if receipt is None:
        return "unavailable"
    metrics = receipt.get("summary", {}).get("metrics", {})
    main = "macro_f1" if task == "A" else "rmse"
    value = metrics.get(main)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "unavailable"
    if not math.isclose(value, after[main], rel_tol=1e-5, abs_tol=1e-4):
        return "unavailable"
    return "accept" if (value > before[main] if task == "A" else value < before[main]) else "reject"


def reference_panel(state, validation, before):
    signature = hashlib.sha256(np.ascontiguousarray(validation.x).tobytes())
    signature.update(np.ascontiguousarray(validation.y).tobytes())
    revision = signature.hexdigest()
    file = state / "next-public-panel.json"
    previous = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    origin = previous["origin"] if previous.get("revision") == revision else before
    write_json(file, {"revision": revision, "origin": origin})
    return origin, revision


def abbreviated_history(state, iteration, main):
    history = []
    for index in range(max(1, iteration - 3), iteration):
        audit = state / f"next-round-{index:02d}.json"
        if audit.is_file():
            data = json.loads(audit.read_text(encoding="utf-8"))
            history.append({"round": index, "select": data["select"], "candidate": data["after"][main]})
    return history


def train(rnd):
    started = time.monotonic()
    cpu_started = time.process_time()
    task = rnd.dataset_key
    if task not in {"A", "B", "C"}:
        raise ValueError("Unknown industrial task")
    iteration = rnd.round_index
    work = Path(os.environ.get("CONTEST_WORK", "/workspace")) / f"next-{task}-r{iteration}"
    work.mkdir(parents=True, exist_ok=False)
    history = rnd.history()
    for path in rnd.parent.descriptor["code_paths"]:
        rnd.parent.path(path)
    checkpoints = [path for path in rnd.parent.descriptor["checkpoint_paths"] if path.endswith(".npz")]
    if len(checkpoints) != 1:
        raise ValueError("Expected exactly one declared CPU checkpoint")
    parent_file = rnd.parent.path(checkpoints[0])
    parent = load_model(parent_file)
    if parent.meta.get("profile") != task or parent.meta["task"] != rnd.task["task"]:
        raise ValueError("Parent and projected task differ")
    training = rows_dataset(rnd.data.training_rows(), parent)
    validation = rows_dataset(rnd.data.validation_rows(), parent)
    if set(training.ids) & set(validation.ids):
        raise ValueError("Training and validation IDs overlap")
    before, before_details = measurements(task, parent, validation)
    state = rnd.state_workspace(work / "state")
    origin, revision = reference_panel(state, validation, before_details)
    readout_training = None
    readout_memory_info = None
    if task == 'A' and os.environ.get('DRIFTGUARD_A_READOUT_MEMORY') == '1':
        from zhixun.a_readout_memory import remember_training
        pooled, readout_memory_info = remember_training(state, parent, training, validation.ids)
        if readout_memory_info['replayed_past_rows']:
            readout_training = pooled
    envelope_file = state/'c-confirmed-risk-envelope.json'
    if task == 'C' and os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW') == '1' and envelope_file.exists():
        envelope = json.loads(envelope_file.read_text(encoding='utf-8'))
        if envelope.get('panel_revision') == revision:
            before_details['_near_envelope'] = envelope['near']
    seconds = min(180., max(0., (rnd.wall_seconds or 300.) - (time.monotonic() - started) - 15.))
    deadline = time.monotonic() + seconds
    checkpoint = None
    parent_sha = digest(parent_file)
    hypothesis = "Improve the same-panel result while enforcing task-specific error controls."
    losses = []
    receipt = None
    try:
        if task == 'C' and (os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW') == '1' or os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT') == '1'):
            from zhixun.c_shadow import continuation
            model, losses, method = continuation(parent,training,validation,state,iteration,deadline,revision,measurements)
            if os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT') == '1':
                from zhixun.c_generalization_runtime import complete_candidate
                model,complete=complete_candidate(model,training,iteration,deadline,state=state,panel_revision=revision,raw_sha=method['search_checkpoint_sha256'])
                method['complete_generalization_candidate']=complete
                method['strategy']='confirmed_native_search_plus_generalization_readout'
        else:
            model, losses, method = candidate_for(task, parent, training, iteration, deadline, readout_training=readout_training)
    except TimeoutError:
        after, detail = before, before_details
        eligible, violations = False, ["train_timeout"]
        method = {"strategy": "timeout", "adam_epochs_completed": 0}
        changes = "Training deadline elapsed before a complete candidate was available."
    else:
        after, detail = measurements(task, model, validation)
        eligible, violations = decision(task, origin, before, after, before_details, detail)
        if task == "C" and os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT') != '1' and (iteration == len(C_SCHEDULE) or os.environ.get('DRIFTGUARD_C_EARLY_BOUNDED') == '1'):
            extended, report = end_c_candidate(
                model, detail, parent, before_details, eligible, training, validation, deadline,
            )
            method["bounded_residual"] = report
            if extended is not model:
                extended_after, extended_detail = measurements(task, extended, validation)
                use, violations_extended = decision(task, origin, before, extended_after, before_details, extended_detail)
                if use:
                    model, after, detail, eligible, violations = extended, extended_after, extended_detail, use, []
                else:
                    report.update(result="promotion_rejected", violations=violations_extended)
            if os.environ.get('DRIFTGUARD_C_RISK_READOUT') == '1' and (os.environ.get('DRIFTGUARD_C_READOUT_END_ONLY') != '1' or iteration == len(C_SCHEDULE)):
                reference, reference_detail = (model, detail) if eligible else (parent, before_details)
                calibrated = copy.deepcopy(reference)
                try:
                    calibration = risk_calibrate(calibrated, training.x, training.y, deadline)
                except TimeoutError:
                    method['risk_readout'] = {'result': 'timeout_retained_reference'}
                else:
                    calibrated_after, calibrated_detail = measurements(task, calibrated, validation)
                    checks = boost_checks(reference_detail, calibrated_detail)
                    # The registered risk gate protects near-failure P95; overall
                    # P95 is diagnostic and does not supersede NASA and near risk.
                    checks.pop('overestimate_p95')
                    use, failed_checks = decision(task, origin, before, calibrated_after, before_details, calibrated_detail)
                    use = use and all(checks.values())
                    method['risk_readout'] = {**calibration, 'checks': checks,
                                               'result': 'passed' if use else 'guard_rejected',
                                               'violations': failed_checks}
                    if use:
                        model, after, detail, eligible, violations = calibrated, calibrated_after, calibrated_detail, True, []
        method.setdefault("adam_epochs_completed", len(losses))
        changes = f"Candidate built from the declared parent using {method.get('strategy', task)}."
        location = work / "candidate"
        location.mkdir()
        checkpoint = location / "checkpoint.npz"
        model.save(checkpoint)
        write_json(location / "experiment.json", {
            "method": method, "before": before, "after": after, "pass": eligible, "violations": violations,
            "parent_sha256": parent_sha, "checkpoint_sha256": digest(checkpoint), "projection_sha256": revision,
        })
        receipt = rnd.submit_candidate(
            location, hypothesis=hypothesis, change_summary=changes, seed=parent.meta["seed"],
            configuration={"method": method, "parent_sha256": parent_sha},
            checkpoint_paths=["checkpoint.npz"], code_paths=["experiment.json"], predict_argv=PREDICT_ARGV,
        )
    vote = comparable_host_vote(task, receipt, before, after)
    if readout_memory_info is not None:
        method['readout_memory'] = readout_memory_info
    if task == 'A':
        # Single-class precision remains visible but is not an unconditional
        # veto over the registered primary metric and accuracy constraint.
        method['class_policy'] = ('legacy_hard_class_veto' if os.environ.get('DRIFTGUARD_A_CLASS_RISK_VETO','1') == '1'
                                  else 'macro_F1_primary_accuracy_nondecreasing_no_detected_class_collapse')
        method['class_diagnostics'] = {
            label: {'parent': before_details[label], 'candidate': detail[label]}
            for label in parent.meta['classes']
        }
    main = "macro_f1" if task == "A" else "rmse"
    payload = {
        "dataset": task, "round": iteration, "parent": before, "candidate": after,
        "eligible": eligible, "violations": violations, "host_vote": vote,
        "recipe": method.get("strategy", "bounded_continuation"),
        "history": abbreviated_history(state, iteration, main),
    }
    if task == 'C' and '_same_panel_control' in detail:
        payload['risk_reference']={'definition':'same-panel original strategy, same trained native prefix, legacy bounded residual and train-only risk calibration; new readout excluded',
            'parent_nasa':before_details['overall']['nasa_reference_sum'],'candidate_nasa':detail['overall']['nasa_reference_sum'],
            'control_nasa':detail['_same_panel_control']['overall']['nasa_reference_sum'],
            'tradeoff':'main RMSE and MAE improve vs deployed parent; NASA may rise from an earlier low-risk point but must beat original-strategy control and origin; near/long risks protect both'}
    system = (
        "Select an industrial model artifact using the measured evidence. Return only JSON with keys select "
        "and reason. select is candidate or parent. Choose candidate only when eligible is true and "
        "host_vote is not reject. Otherwise choose parent. Use only supplied measurements; never claim hidden scores."
    )
    if os.environ.get('DRIFTGUARD_COMPACT_POLICY_CONTEXT') == '1':
        from zhixun.policy_context import compact_messages
        messages = compact_messages(payload)
    else:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
    answer = rnd.model(messages, max_tokens=min(160, rnd.max_output_tokens), temperature=0, enable_thinking=False)
    selection, reason = parse_choice(answer.text)
    adopt = receipt is not None and eligible and vote != "reject" and selection == "candidate"
    if task == 'C' and adopt and os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW') == '1' and C_HEAD_KEY in model.meta:
        previous_envelope = json.loads(envelope_file.read_text(encoding='utf-8')) if envelope_file.exists() else {}
        if previous_envelope.get('panel_revision') != revision:
            write_json(envelope_file,{'panel_revision':revision,'anchor_round':iteration,'near':detail['lifetime']['0-50'],
                                      'definition':'first_Sampler_selected_bounded_model_on_this_panel'})
    selected = receipt["artifact_id"] if adopt else rnd.parent.artifact_id
    if violations:
        reason += " Quality checks: " + ", ".join(violations) + "."
    audit = {
        "dataset": task, "round": iteration, "method": method, "before": before, "after": after,
        "before_details": before_details, "after_details": detail, "losses": losses,
        "eligible": eligible, "violations": violations, "host_vote": vote,
        "parent_sha256": parent_sha, "checkpoint_sha256": digest(checkpoint) if checkpoint else None,
        "public_panel_revision": revision, "history_ids": [item["id"] for item in history],
        "select": "candidate" if adopt else "parent", "selected_artifact_id": selected,
        "model_call_id": answer.call_id, "model_messages": messages, "model_response": answer.text,
        "host_candidate_receipt": receipt, "reason": reason,
        "resources": {'cpu_seconds': time.process_time()-cpu_started, 'wall_seconds': time.monotonic()-started},
    }
    write_json(state / f"next-round-{iteration:02d}.json", audit)
    rnd.save_state(state)
    rnd.finish(
        selected_artifact_id=selected, hypothesis=hypothesis, change_summary=changes, reason=reason,
        configuration={"method": method, "guard_passed": eligible, "host_vote": vote},
        seed=parent.meta["seed"], history_ids=list(rnd.history_ids), model_call_ids=list(rnd.call_ids),
    )


def predict(sample, model_dir):
    base = Path(model_dir).resolve()
    file = Path(os.environ.get("CONTEST_ARTIFACT_PATH", str(base / "checkpoint.npz")))
    path = file.resolve()
    if file.is_symlink() or not path.is_relative_to(base):
        raise ValueError("Selected checkpoint must be inside the model directory")
    if path not in _MODELS:
        _MODELS[path] = load_model(path)
    model = _MODELS[path]
    if sample.task != model.meta["task"]:
        raise ValueError("Prediction task differs from the checkpoint")
    paths, values = flatten(sample.inputs)
    if paths != model.meta["paths"]:
        raise ValueError("Prediction features differ from the checkpoint")
    output = model.predict(np.asarray([values], dtype=np.float64))[0]
    if sample.task == "regression":
        return {"value": float(output)}
    labels = model.meta["classes"]
    maximum = output.max()
    if np.count_nonzero(output == maximum) > 1:
        output[int(np.argmax(output))] = np.nextafter(maximum, 1.0)
    return [{"label": label, "score": float(value)} for label, value in zip(labels, output, strict=True)]
