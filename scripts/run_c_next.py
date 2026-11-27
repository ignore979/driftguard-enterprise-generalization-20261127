"""Reproduce C continuation and compare preregistered train-only proposals."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, perf_counter, process_time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT.parent / "driftguard-enterprise-b"
sys.path.insert(0, str(ROOT / "src"))
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BASELINE_CPU_THREADS"):
    os.environ[name] = "1"

import numpy as np

from zhixun.c_model import c_metrics
from zhixun.c_next import STRATEGIES, continue_c_next
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.c_round_model import OPERATING_SETTING, continue_c, promote_c
from zhixun.contest_c_runtime import C_SCHEDULE
from zhixun.data import digest, load_dataset, verify_inputs, verify_parent, verify_split, write_json
from zhixun.vendor.model import Model


PRIOR = LOCKED / "artifacts/c-host-20261124T015915-aa10/C-SDK-real-Sampler/checkpoint.npz"
PRIOR_SHA256 = "0312855b7d51a9baae737cc6ca11296dd1bc25ca8172ca9da9acddb2e4752d72"


def evaluate(model, x, y, subsets):
    prediction = model.predict(x)
    setting = model.meta["paths"].index(OPERATING_SETTING)
    regimes = np.rint(x[:, setting]).astype(int)
    slices = {"0-50": y < 50, "300+": y >= 300}
    result = {
        "overall": c_metrics(prediction, y),
        "lifetime": {name: c_metrics(prediction[keep], y[keep]) for name, keep in slices.items() if np.any(keep)},
        "regimes": {str(regime): c_metrics(prediction[regimes == regime], y[regimes == regime])
                    for regime in np.unique(regimes)},
    }
    result["source_subsets"] = {}
    for name in np.unique(subsets):
        keep = subsets == name
        result["source_subsets"][str(name)] = {
            "overall": c_metrics(prediction[keep], y[keep]),
            **{band: c_metrics(prediction[keep & lifetime], y[keep & lifetime])
               for band, lifetime in slices.items() if np.any(keep & lifetime)},
        }
    return result


def summary(metrics):
    ov, near = metrics["overall"], metrics["lifetime"]["0-50"]
    return {**{key: ov[key] for key in ("rmse", "mae", "nasa_reference_sum", "overestimate_p95")},
            "near_rmse": near["rmse"], "near_overestimate_p95": near["overestimate_p95"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, default=ROOT)
    cli.add_argument("--arm", choices=("condition", *STRATEGIES), required=True)
    cli.add_argument("--mode", choices=("probe", "replay", "calibration"), default="replay")
    cli.add_argument("--epochs", type=int, default=5, help="Probe budget")
    cli.add_argument("--rate", type=float, default=.0003, help="Probe rate")
    args = cli.parse_args()
    if args.mode == "calibration" and args.arm != "guarded_readout":
        cli.error("Calibration mode requires guarded_readout")
    source = args.source_root.resolve()
    input_manifest = verify_inputs("C", source)
    source = source / "data/C"
    base_file = source / "checkpoint.npz"
    baseline = Model.load(base_file)
    training = load_dataset(source / "train.jsonl", baseline, "C")
    validation = load_dataset(source / "validation.jsonl", baseline, "C")
    with (source / "validation.jsonl").open(encoding="utf-8") as stream:
        subsets = np.array([json.loads(line)["meta"]["source_subset"] for line in stream if line.strip()])
    verify_parent(baseline, "C", training)
    verify_split(training, validation)
    if digest(PRIOR) != PRIOR_SHA256:
        raise ValueError("The prior C artifact no longer matches the recorded baseline")
    old = Model.load(PRIOR)
    old_metrics = evaluate(old, validation.x, validation.y, subsets)
    starting_file = base_file if args.mode == "replay" else PRIOR
    schedule = {"replay": C_SCHEDULE, "probe": [(args.epochs, args.rate)], "calibration": [(0, 0.0)]}[args.mode]
    parent = Model.load(starting_file)
    initial = evaluate(parent, validation.x, validation.y, subsets)
    chosen, selected = initial, starting_file
    output = ROOT / "artifacts" / f"c-next-{args.mode}-{args.arm}-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    output.mkdir(parents=True, exist_ok=False)
    record = {"mode": args.mode, "arm": args.arm, "schedule": schedule,
              "dataset": "official_public_C", "training_rows": len(training.y), "validation_rows": len(validation.y),
              "training_groups": len(training.groups), "validation_groups": len(validation.groups),
              "data_sha256": {k: v["sha256"] for k, v in input_manifest["files"].items()},
              "candidate_module_sha256": digest(ROOT / "src/zhixun/c_next.py"),
              "risk_calibration_sha256": digest(ROOT / "src/zhixun/c_risk_calibration.py"),
              "runner_sha256": digest(Path(__file__)),
              "prior_artifact_sha256": PRIOR_SHA256,
              "initial": initial, "prior": old_metrics, "rounds": []}
    write_json(output / "registration.json", record)
    print("START", output, summary(initial), flush=True)
    for round_number, (epochs, rate) in enumerate(schedule, 1):
        start, cpu_start = perf_counter(), process_time()
        method = continue_c if args.arm == "condition" else continue_c_next
        deadline = monotonic() + 180
        if args.mode == "calibration":
            candidate = copy.deepcopy(parent)
            losses = []
            audit = {"risk_calibration": risk_calibrate(candidate, training.x, training.y, deadline)}
        else:
            candidate, losses, audit = method(parent, training.x, training.y, epochs=epochs, learning_rate=rate,
                                               strategy=args.arm, deadline=deadline)
        candidate_wall, candidate_cpu = perf_counter() - start, process_time() - cpu_start
        metrics = evaluate(candidate, validation.x, validation.y, subsets)
        gates = promote_c(initial, chosen, metrics)
        directory = output / f"r{round_number:02d}"
        directory.mkdir()
        artifact = directory / "checkpoint.npz"
        candidate.save(artifact)
        item = {"round": round_number, "epochs": epochs, "rate": rate, "audit": audit,
                "train_loss": losses, "parent_sha256": digest(selected), "candidate_sha256": digest(artifact),
                "metrics": metrics, "promote": gates, "comparison_to_prior": summary(metrics),
                "training_wall_seconds": candidate_wall, "training_cpu_seconds": candidate_cpu}
        if gates["pass"]:
            chosen, selected, parent = metrics, artifact, Model.load(artifact)
        item["chosen_sha256"] = digest(selected)
        write_json(directory / "round.json", item)
        record["rounds"].append(item)
        print("ROUND", args.arm, round_number, "pass" if gates["pass"] else "retain",
              summary(metrics), round(candidate_wall, 3), flush=True)
    record.update(selected=chosen, selected_sha256=digest(selected), selected_path=str(selected),
                  prior_comparison={"selected": summary(chosen), "prior": summary(old_metrics)})
    write_json(output / "result.json", record)
    print("DONE", output / "result.json", record["prior_comparison"], flush=True)


if __name__ == "__main__":
    main()
