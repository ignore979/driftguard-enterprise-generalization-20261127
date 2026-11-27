"""Compare every authorized public prediction against the offline Docker SDK."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun.contest_next_runtime import load_model, measurements
from zhixun.data import digest, load_dataset, verify_inputs, write_json


def check(task, checkpoint, tag, build_sha, study):
    stage = study / task
    stage.mkdir()
    spec = verify_inputs(task, ROOT)
    model = load_model(checkpoint / "checkpoint.npz")
    task_type = model.meta["task"]
    panel = ROOT / "data" / task / "validation.jsonl"
    data = load_dataset(panel, model, task)
    expected = model.predict(data.x)
    metrics, details = measurements(task, model, data)
    config = {"task": task, "scope": "authorized public prediction only", "image_archive_sha256": build_sha,
              "checkpoint_sha256": digest(checkpoint / "checkpoint.npz"), "validation_sha256": digest(panel),
              "prediction_mode": "read-only Linux SDK predict, network disabled"}
    config.update(seed=42,code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  adoption_conditions='all predictions match fixed selected checkpoints within numeric tolerance',
                  new_annotation_rows=0,model_tokens=0)
    request = stage / "inputs.jsonl"
    with panel.open(encoding="utf-8") as source, request.open("w", encoding="utf-8") as output:
        for line in source:
            row = json.loads(line)
            output.write(json.dumps({"task": task_type, "inputs": row["inputs"]}, ensure_ascii=False) + "\n")
    observed = stage / "predictions.jsonl"
    cmd = ["docker", "run", "--rm", "-i", "--read-only", "--network", "none", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges",
           "--mount", f"type=bind,source={checkpoint},target=/model,readonly", tag, "predict"]
    started = time.perf_counter()
    try:
        with request.open("rb") as inputs, observed.open("wb") as predictions, (stage / "docker.stderr").open("wb") as log:
            subprocess.run(cmd, stdin=inputs, stdout=predictions, stderr=log, check=True, timeout=300)
        with observed.open(encoding="utf-8") as stream:
            outputs = [json.loads(line)["outputs"] for line in stream]
        if task_type == "classification":
            labels = model.meta["classes"]
            if any([item["label"] for item in row] != labels for row in outputs):
                raise ValueError("SDK returned a different label contract")
            actual = np.asarray([[item["score"] for item in row] for row in outputs])
        else:
            actual = np.asarray([row["value"] for row in outputs])
        np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=1e-10)
        if task_type == "classification":
            np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
        scalar = {f"validation/{key}": value for key, value in metrics.items() if isinstance(value, (int, float))}
        scalar.update({"parity/rows": len(actual), "parity/max_abs_delta": float(np.abs(actual - expected).max()),
                       "parity/pass": 1, "parity/wall_seconds": time.perf_counter() - started})
        result = {"status": "passed", "metrics": metrics, "details": details,
                  "predictions_sha256": digest(observed), "public_input_hashes": spec["files"]}
    except (ValueError, AssertionError, subprocess.SubprocessError) as error:
        scalar = {"parity/pass": 0, "parity/wall_seconds": time.perf_counter() - started}
        result = {"status": "failed", "error_type": type(error).__name__, "error": str(error)[:1200]}
    result.update(publish_configuration={**config, "status": result["status"]},
                  publish_metrics=[{"step": 1, "metrics": scalar}])
    write_json(stage / "result.json", result)
    print(task, result["status"], scalar, flush=True)
    return result["status"] == "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_status", type=Path)
    for task in "ABC":
        parser.add_argument(task, type=Path, help=f"Directory containing task {task}'s checkpoint.npz")
    args = parser.parse_args()
    info = json.loads(args.build_status.read_text(encoding="utf-8"))
    if info["mode"] != "docker_image_save" or not info["native_linux_runtime_verified"]:
        raise ValueError("An actual Docker build with native verification is required")
    archive = Path(info["archive_validation"]["archive"])
    checksum = digest(archive)
    if checksum != info["archive_validation"]["sha256"]:
        raise ValueError("Image archive differs from the verified build")
    study = ROOT / "artifacts" / f"c-study-image-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    study.mkdir()
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks = [executor.submit(check, task, getattr(args, task).resolve(), info["tag"], checksum, study)
                 for task in "ABC"]
        passed = all([task.result() for task in tasks])
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/publish_enterprise_runs.py"), str(study)],
                   cwd=ROOT, check=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
