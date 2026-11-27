"""Run paired protected gas continuations on the official fixed validation split."""

from __future__ import annotations

import argparse
import copy
from datetime import UTC, datetime
from pathlib import Path
import sys
from time import perf_counter, process_time
from uuid import uuid4

from run_a_study import ROOT, SCHEDULE, logged_metrics

import numpy as np

from zhixun.a_gas_runtime import RIDGE, ROBUST_SHARE, enable_gas_head, fit_gas_head, gas_promotion
from zhixun.bearing_swanlab import PROJECT, WORKSPACE
from zhixun.data import digest, load_dataset, verify_inputs, verify_parent, verify_split, write_json
from zhixun.metrics import promotion, score
from zhixun.model_extension import ClassWeightedModel
from zhixun.tracking import Recorder
from zhixun.vendor.model import Model

ARMS = ("A-static", "A-legacy", "A-robust")
POWER = 1.5


def measures(model, validation):
    metrics, detail, probabilities = score(model, validation)
    count = len(validation.y)
    labels = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    correct = labels == validation.y
    ece = 0.
    for i in range(10):
        member = bins == i
        if member.any():
            ece += member.mean() * abs(confidence[member].mean() - correct[member].mean())
    metrics.update(
        nll=float(-np.log(np.maximum(probabilities[np.arange(count), validation.y], 1e-300)).mean()),
        brier=float(np.square(probabilities - np.eye(probabilities.shape[1])[validation.y]).sum(axis=1).mean()),
        ece_10=float(ece),
    )
    return metrics, detail, probabilities


def run_arm(folder, config, parent_file, training, validation):
    folder.mkdir()
    selected = Model.load(parent_file)
    names = selected.meta["classes"]
    before, details, _ = measures(selected, validation)
    baseline = {"metrics": before, "per_class": details}
    chosen_round, chosen_file = 0, parent_file
    records = []
    log = Recorder(folder, config, mode="offline", project=PROJECT, workspace=WORKSPACE)
    arm = config["arm"]
    schedule = () if arm == "A-static" else SCHEDULE
    try:
        log.log(0, logged_metrics("selected", before, details, names))
        for step, (epochs, rate) in enumerate(schedule, 1):
            candidate = copy.deepcopy(selected)
            candidate.__class__ = ClassWeightedModel
            candidate.meta["learning_rate"] = rate
            start_wall, start_cpu = perf_counter(), process_time()
            losses = candidate.fit(training.x, training.y, epochs, cw_power=POWER)
            gas = None
            if arm == "A-robust":
                candidate, gas = fit_gas_head(candidate, training.x, training.y)
            seconds_cpu, seconds_wall = process_time() - start_cpu, perf_counter() - start_wall
            after, after_details, _ = measures(candidate, validation)
            if arm == "A-robust":
                eligible, rule = gas_promotion(before, after, details, after_details)
            else:
                eligible, rule = promotion(before, after, "A")
            path = folder / f"r{step:02d}.npz"
            candidate.save(path)
            record = {
                "round": step, "epochs": epochs, "learning_rate": rate, "losses": losses,
                "cpu_seconds": seconds_cpu, "wall_seconds": seconds_wall, "adopted": eligible,
                "guard": rule, "gas_readout": gas, "parent_sha256": digest(chosen_file),
                "candidate_checkpoint_sha256": digest(path), "optimizer_steps_added":
                    candidate.meta["steps"] - selected.meta["steps"],
                "parent_metrics": before, "candidate_metrics": after, "candidate_per_class": after_details,
            }
            if eligible:
                selected, chosen_file, chosen_round = candidate, path, step
                before, details = after, after_details
            record.update(selected_round=chosen_round, selected_sha256=digest(chosen_file),
                          selected_metrics=before, selected_per_class=details)
            records.append(record)
            log.log(step, {
                **logged_metrics("candidate", after, after_details, names),
                **logged_metrics("selected", before, details, names),
                "decision/adopted": float(eligible), "training/epochs": epochs,
                "training/optimizer_steps": record["optimizer_steps_added"],
                "training/loss": losses[-1], "training/learning_rate": rate,
                "training/cpu_seconds": seconds_cpu, "training/wall_seconds": seconds_wall,
            })
            print(f"{arm} r{step}: cand {after['accuracy']:.6f}/{after['macro_f1']:.6f}; "
                  f"selected r{chosen_round} {before['accuracy']:.6f}/{before['macro_f1']:.6f}",
                  flush=True)
        final = folder / "checkpoint.npz"
        selected.save(final)
        restored = enable_gas_head(Model.load(final))
        metrics, per_class, probabilities = measures(restored, validation)
        live_probs = np.concatenate([restored.predict(row[None, :]) for row in validation.x])
        max_error = float(np.max(np.abs(probabilities - live_probs)))
        if (metrics != before or per_class != details or max_error > 1e-10
                or not np.array_equal(probabilities.argmax(1), live_probs.argmax(1))):
            raise ValueError("Saved checkpoint or row-at-a-time inference changed gas results")
    except BaseException:
        log.finish(failed=True)
        raise
    log.finish()
    result = {
        "arm": arm, "scope": config["scope"], "baseline": baseline,
        "after": {"metrics": metrics, "per_class": per_class},
        "parent_sha256": digest(parent_file), "checkpoint_sha256": digest(final),
        "selected_round": chosen_round,
        "selected_rounds": [r["round"] for r in records if r["adopted"]],
        "training_cpu_seconds": sum(r["cpu_seconds"] for r in records),
        "training_wall_seconds": sum(r["wall_seconds"] for r in records),
        "rowwise_predict_check": {"rows": len(validation.y), "max_abs_probability_delta": max_error},
        "rounds": records,
        "swanlab": {**log.reference(), "configuration": config},
    }
    write_json(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    source_root = args.data_root.resolve()
    source = verify_inputs("A", source_root)
    data = source_root / "data/A"
    parent_file = data / "checkpoint.npz"
    starting = Model.load(parent_file)
    train = load_dataset(data / "train.jsonl", starting, "A")
    verify_parent(starting, "A", train)
    folder = ROOT / "artifacts" / f"a-study-shape-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    folder.mkdir(parents=True)
    registration = {
        "study": folder.name, "scope": "official_public_a_validation_local_not_hidden",
        "source": source, "train_rows": len(train.y), "source_sha256": digest(Path(__file__)),
        "readout_source_sha256": digest(ROOT / "src/zhixun/a_gas_runtime.py"),
        "paired_schedule": [list(spec) for spec in SCHEDULE], "cw_power": POWER, "arms": list(ARMS),
        "fixed_readout": {"ridge": RIDGE, "readout_logit_share": ROBUST_SHARE},
        "selection": "Macro-F1 must improve, accuracy cannot decline, robust guard forbids new class collapse",
        "validation_use": "candidate adoption and local reporting only; no validation examples in fit",
    }
    write_json(folder / "registration.json", registration)
    validation = load_dataset(data / "validation.jsonl", starting, "A")
    verify_split(train, validation)
    results = []
    print(f"STUDY {folder}", flush=True)
    for arm in ARMS:
        config = {**registration, "arm": arm}
        results.append(run_arm(folder / arm, config, parent_file, train, validation))
        write_json(folder / "summary.json", {"registration": registration, "runs": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
