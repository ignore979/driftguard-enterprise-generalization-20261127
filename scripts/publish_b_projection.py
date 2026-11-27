"""Publish closed B projection studies to the team's existing SwanLab project."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import local

from publish_enterprise_runs import ROOT, materialize, read
from zhixun.bearing_swanlab import connect, publish_run
from zhixun.data import digest, write_json

STUDY = ROOT / "artifacts/b-projection-upgrade"


def scalars(groups):
    return {
        f"{group}/{key}": float(value)
        for group, values in groups.items()
        for key, value in (values or {}).items()
        if isinstance(value, (float, int))
    }


def offline_groups(report):
    return {
        "overall": report["overall"],
        "device": {"macro_rmse": report["bearing_mean_rmse"],
                   "worst_rmse": report["bearing_worst_rmse"]},
        **{f"device/{key}": value for key, value in report["bearings"].items()},
        **{f"rul/{key}": value for key, value in report["rul_ranges_minutes"].items()},
    }


def write_arm(name, history, config):
    arm = STUDY / name
    arm.mkdir(parents=True, exist_ok=True)
    result_file = arm / "result.json"
    result = {"publish_configuration": config, "publish_metrics": history}
    if result_file.is_file() and read(result_file) != result:
        raise ValueError(f"Recorded metrics changed for {name}")
    if not result_file.is_file():
        write_json(result_file, result)
    return arm


def materialize_primary():
    published = read(STUDY / "result.json")
    identity = {
        "task": "B",
        "suite": STUDY.name,
        "source_artifact_sha256": digest(STUDY / "result.json"),
        "parent_sha256": published["parent_sha256"],
        "training_sha256": published["training_sha256"],
        "validation_sha256": published["validation_sha256"],
        "scope": published["scope"],
    }
    queue = []
    for name, row in published["matched_controls"].items():
        losses = row.get("losses", row.get("trace", []))
        history = [{"step": index, "metrics": {"solver/objective_or_train_loss": value}}
                   for index, value in enumerate(losses, 1)]
        report = offline_groups(row["offline"])
        report.update(near_failure=row["host"]["near_failure"], fit_timing=row.get("times", {}))
        config = {**identity, "strategy": name, **row.get("plan", {}),
                  "serving_group_metadata_required": False,
                  "training_group_metadata_required": name == "prior_b2_group_balanced_adam5"}
        if name == "prior_b2_group_balanced_adam5":
            config["historical_checkpoint_sha256"] = row["reproduced_checkpoint_sha256"]
            config["scope"] = "historical_control_with_training_metadata_outside_host_projection"
        if name == "host_projection_residual":
            config.update(row["fit"], checkpoint_sha256=published["checkpoint_sha256"])
        queue.append(write_arm(f"b-projection-{name.replace('_', '-')}", [
            *history, {"step": len(losses) + 1, "metrics": scalars(report)},
        ], config))

    replay = []
    for row in published["simulated_rounds"]:
        terminal = {"adopted": row["adopted_by_local_gate"], **row["promotion"]["checks"]}
        replay.append({"step": row["round"], "metrics": scalars({
            **row["candidate"], "decision": terminal,
            "fit": {"solver_iterations": row["fit"]["solver_iterations"]},
        })})
    queue.append(write_arm("b-projection-fixed-panel-repeat", replay, {
        **identity, "scope": "same_official_public_train_and_validation_in_each_round",
        "strategy": "native_residual_with_current_parent_and_static_tail_guards",
    }))

    cold = published.get("cold_training_bearing_stress")
    if cold:
        history = [{"step": index, "metrics": scalars({
            **offline_groups(cold[key]), "decision": decision,
        })} for index, key, decision in (
            (0, "baseline", {}),
            (1, "proposal", {**cold["group_gate"]["checks"], "passed": cold["group_gate"]["passes"],
                             "bearings_improved": len(cold["group_gate"]["bearings_improved"])}),
        )]
        queue.append(write_arm("b-projection-cold-bearing-stress", history, {
            **identity, "scope": cold["scope"],
            "fold_parent": "fresh_24_hidden_fit_on_fold_train_only",
            "baseline_step": 0, "proposal_step": 1,
        }))
    return queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    primary = materialize_primary()
    arms = primary if args.primary_only else sorted(path.parent for path in STUDY.glob("*/result.json"))
    queue = [(arm, *materialize(arm)) for arm in arms]
    print(f"READY: {len(queue)} B journals", flush=True)
    if args.prepare_only:
        return 0

    connect()
    context = local()

    def sync(arm, configuration, logs):
        if not hasattr(context, "api"):
            context.api = connect()
        return publish_run(ROOT, arm, configuration, context.api, log_root=logs)

    index_file = STUDY / "swanlab_index.json"
    receipts = read(index_file) if index_file.is_file() else {}
    missing = False
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks = {executor.submit(sync, *entry): entry[0] for entry in queue}
        for future in as_completed(tasks):
            name = tasks[future].name
            try:
                receipt = future.result()
            except Exception as error:
                receipt = {"status": "error", "failure": type(error).__name__,
                           "cloud_record_verified": False}
            receipts[name] = receipt
            missing |= not receipt["cloud_record_verified"]
            write_json(index_file, receipts)
            print(name, receipt["status"], receipt.get("cloud_url", ""), flush=True)
    return int(missing)


if __name__ == "__main__":
    raise SystemExit(main())
