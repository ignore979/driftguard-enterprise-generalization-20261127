"""Publish each completed C development run and verify its cloud measurements."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import local

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun.bearing_swanlab import PROJECT, WORKSPACE, connect, publish_run
from zhixun.data import digest, write_json
from zhixun.tracking import Recorder


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scalar_metrics(role, metrics):
    names = ("rmse", "mae", "nasa_reference_sum", "signed_bias", "overestimate_p95")
    values = {f"{role}/{name}": metrics["overall"][name] for name in names}
    for band, group in metrics["lifetime"].items():
        label = "near" if band == "0-50" else "long"
        for name in names:
            values[f"{role}/{label}/{name}"] = group[name]
    for subset, group in metrics.get("source_subsets", {}).items():
        values[f"{role}/{subset}/rmse"] = group["overall"]["rmse"]
    return values


def materialize(folder):
    result_file = folder / "result.json"
    finished = result_file.is_file()
    if finished:
        result = read(result_file)
    else:
        result = read(folder / "registration.json")
        result["rounds"] = [read(path) for path in sorted(folder.glob("r*/round.json"))]
        if not 0 < len(result["rounds"]) < len(result["schedule"]):
            raise ValueError("Partial publication requires a stopped run with measured rounds")
        result["selected_sha256"] = result["rounds"][-1]["chosen_sha256"]
    config = {key: result[key] for key in (
        "mode", "arm", "schedule", "dataset", "training_rows", "validation_rows",
        "training_groups", "validation_groups", "data_sha256", "candidate_module_sha256",
        "prior_artifact_sha256", "selected_sha256",
    )}
    if "runner_sha256" in result:
        config["runner_sha256"] = result["runner_sha256"]
    if "risk_calibration_sha256" in result:
        config["risk_calibration_sha256"] = result["risk_calibration_sha256"]
    config.update(
        **({"result_sha256": digest(result_file)} if finished else {
            "registration_sha256": digest(folder / "registration.json"),
            "experiment_completed": False,
            "observed_rounds": len(result["rounds"]),
        }),
        evaluation_scope="local replay on official public C validation",
        training_scope="SDK input values and official training targets only",
    )
    selected = result["initial"]
    baseline = scalar_metrics("selected", selected)
    history = [{"step": 0, "metrics": baseline}]
    for row in result["rounds"]:
        adopted = row["promote"]["pass"]
        candidate = row["metrics"]
        selected = candidate if adopted else selected
        metrics = {
            **scalar_metrics("candidate", candidate), **scalar_metrics("selected", selected),
            "decision/adopted": int(adopted), "training/epochs": row["epochs"],
            "training/learning_rate": row["rate"],
            "training/wall_seconds": row["training_wall_seconds"],
            "training/cpu_seconds": row["training_cpu_seconds"],
        }
        if row["train_loss"]:
            metrics["training/last_epoch_loss"] = row["train_loss"][-1]
        if calibration := row["audit"].get("risk_calibration"):
            metrics["calibration/accepted_steps"] = calibration["accepted_steps"]
            if "risk_order" in calibration:
                metrics["calibration/rms_change_cycles"] = calibration["rms_change_cycles"]
                for name, change in zip(calibration["risk_order"], calibration["training_only_risk_change"],
                                        strict=True):
                    metrics[f"calibration/train_delta_{name}"] = change
        history.append({"step": row["round"], "metrics": metrics})
    local_history = folder / "history.jsonl"
    if local_history.is_file():
        old = [json.loads(line) for line in local_history.read_text(encoding="utf-8").splitlines()]
        if old != history:
            raise ValueError("The existing SwanLab history differs from the recorded C experiment")
        return config
    log = Recorder(folder, config, mode="offline", project=PROJECT, workspace=WORKSPACE)
    try:
        for row in history:
            log.log(row["step"], row["metrics"])
    except BaseException:
        log.finish(failed=True)
        raise
    log.finish()
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--include-stopped", action="store_true", help="Allow explicitly named interrupted runs")
    args = parser.parse_args()
    root = ROOT / "artifacts"
    folders = [p.resolve() for p in args.experiments] or sorted(
        p for p in root.glob("c-next-*") if (p / "result.json").is_file()
    )
    if not folders or len(set(folders)) != len(folders) or any(
        folder.parent != root or not folder.name.startswith("c-next-")
        or (not (folder / "result.json").is_file()
            and (not args.include_stopped or not (folder / "registration.json").is_file()))
        for folder in folders
    ):
        parser.error("Provide distinct, completed c-next-* experiment folders under artifacts")
    queue = [(folder, materialize(folder)) for folder in folders]
    print(f"READY: {len(queue)} completed C experiment journals", flush=True)
    if args.offline:
        return 0
    connect()
    context = local()

    def sync(folder, config):
        if not hasattr(context, "api"):
            context.api = connect()
        return publish_run(ROOT, folder, config, context.api)

    index_path = root / "c-next-swanlab-index.json"
    index = read(index_path) if index_path.is_file() else {}
    failed = False
    with ThreadPoolExecutor(max_workers=4) as executor:
        tasks = {executor.submit(sync, folder, config): folder for folder, config in queue}
        for task in as_completed(tasks):
            folder = tasks[task]
            try:
                receipt = task.result()
            except Exception as error:
                receipt = {"status": type(error).__name__, "cloud_record_verified": False}
            failed |= not receipt["cloud_record_verified"]
            index[folder.name] = receipt
            write_json(index_path, index)
            print(folder.name, receipt["status"], receipt.get("cloud_url", ""), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
