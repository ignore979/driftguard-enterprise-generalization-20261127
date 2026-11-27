"""Try bounded C gradient-boosted residuals on authorized public data."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import UTC, datetime
from uuid import uuid4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".research-deps")]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import lightgbm as lgb
from zhixun.data import load_dataset, verify_inputs, verify_split, write_json
from zhixun.vendor.model import Model
from zhixun.c_model import c_metrics

# Registered before running. All fit-stage rules are based only on the training set.
EXPERIMENTS = {
    "parent-control": (0, 1., 1.),
    "residual-plain": (160, 1., 1.),
    "residual-tail-balanced": (160, 1.6, 1.8),
    "residual-long-heavier": (160, 1.05, 2.6),
}


def read_metadata(path: Path) -> tuple[np.ndarray, np.ndarray]:
    subsets, devices = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                metadata = item.get("meta", {})
                subsets.append(str(metadata.get("subset", metadata.get("engine_subset", metadata.get("source", "unknown")))))
                devices.append(str(metadata.get("engine_id", metadata.get("unit", item["id"]))))
    return np.array(subsets), np.array(devices)


def summary(prediction, target) -> dict:
    main = c_metrics(prediction, target)
    near = target < 50
    long = target >= 300
    return {"overall": main, "near": c_metrics(prediction[near], target[near]) if near.any() else {},
            "long": c_metrics(prediction[long], target[long]) if long.any() else {}}


def features(x, parent) -> np.ndarray:
    return np.ascontiguousarray(parent.normalized(x), dtype=np.float32)


def objective(weights, slots):
    def gradients(prediction, dataset):
        target = dataset.get_label()
        error = prediction - target
        # High estimates near failure get additional penalty only on the labeled training side.
        w = weights * np.where(slots & (error > 0), 1.8, 1.)
        return error * w, w
    return gradients


def build(study: Path, parent, train, val, train_meta, val_meta):
    config = {"scope": "C authorized public data only", "source": "fixed historical C local end checkpoint residual",
              "seed": 2026, "config": EXPERIMENTS, "rows_train": len(train.y), "rows_validation": len(val.y),
              "validation_used_for_fit": False}
    write_json(study / "registration.json", config)
    x, xv = features(train.x, parent), features(val.x, parent)
    base_train, base_val = parent.predict(train.x), parent.predict(val.x)
    target_residual = train.y - base_train
    for name, (trees, near_weight, long_weight) in EXPERIMENTS.items():
        start = time.perf_counter()
        dest = study / name
        dest.mkdir()
        fit = None
        prediction = base_val
        if trees:
            weight = np.where(train.y < 50, near_weight, np.where(train.y >= 200, long_weight, 1.))
            training_set = lgb.Dataset(x, label=target_residual, free_raw_data=True)
            settings = {"objective": "regression" if name == "residual-plain" else objective(weight, train.y < 50),
                        "verbosity": -1, "seed": 2026, "deterministic": True, "force_col_wise": True,
                        "num_threads": 1, "learning_rate": .06, "num_leaves": 31, "max_depth": 7,
                        "min_data_in_leaf": 180, "lambda_l2": 12, "max_bin": 63}
            fit = lgb.train(settings, training_set, num_boost_round=trees)
            prediction = np.maximum(0., base_val + fit.predict(xv, num_threads=1))
            fit.save_model(str(dest / "residual.txt"))
        elapsed = time.perf_counter()-start
        stats = summary(prediction, val.y)
        points = {f"{group}/{metric}": val for group, row in stats.items() for metric, val in row.items()
                  if isinstance(val, (int, float))}
        points.update({"train/wall_seconds": elapsed, "train/trees": trees})
        result = {"recipe": name, "metrics": stats, "elapsed_seconds": elapsed, "trees": trees,
                  "publish_configuration": {**config, "recipe": name},
                  "publish_metrics": [{"step": 1, "metrics": points}]}
        write_json(dest / "result.json", result)
        print(name, {key: stats["overall"][key] for key in ("rmse", "mae", "nasa_reference_sum")},
              "near_rmse", stats["near"].get("rmse"), "near_p95", stats["near"].get("overestimate_p95"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.data_root.resolve()
    verify_inputs("C", root)
    parent = Model.load(ROOT / "artifacts/c-host-20261124T015915-aa10/C-SDK-real-Sampler/checkpoint.npz")
    paths = [root / "data" / "C" / name for name in ("train.jsonl", "validation.jsonl")]
    train, val = [load_dataset(path, parent, "C") for path in paths]
    verify_split(train, val)
    study = ROOT / "artifacts" / f"c-study-boost-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    study.mkdir()
    print("STUDY", study, flush=True)
    try:
        build(study, parent, train, val, None, None)
    finally:
        if any(study.glob("*/result.json")):
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/publish_enterprise_runs.py"), str(study)],
                           check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
