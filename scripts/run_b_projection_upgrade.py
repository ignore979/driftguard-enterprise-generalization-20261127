"""Verify the B host projection and compare native residual continuation to fixed controls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

for variable in ("BASELINE_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from zhixun.b_round_model import continue_b, measure_b, promote_b
from zhixun.bearing_study import (
    bearing_gate, bearing_metrics, bearing_weights, fit_weighted_bearing_epoch, load_bearings,
)
from zhixun.contest_runtime import execute_plan, rows_dataset
from zhixun.data import digest, verify_inputs, verify_parent, verify_split, write_json
from zhixun.vendor.model import Model


def host_projection(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                yield {key: row[key] for key in ("id", "inputs", "answer")}


def evaluate(model, val, groups, *, reference=None):
    pred = model.predict(val.x)
    out = {"host": measure_b(pred, val.y), "offline": bearing_metrics(pred, val.y, groups)}
    if reference is not None:
        out["offline_gate_vs_static"] = bearing_gate(reference["offline"], out["offline"])
    return out


def timed(fit):
    cpu, wall = process_time(), perf_counter()
    candidate = fit()
    return candidate, {"cpu_seconds": process_time() - cpu, "wall_seconds": perf_counter() - wall}


def cold_bearing_stress(model, train, groups):
    """Use fresh fold-specific parents to avoid official parent train-device leakage."""
    plain, native = (np.zeros_like(train.y) for _ in range(2))
    for name in np.unique(groups):
        held = groups == name
        x, y = train.x[~held], train.y[~held]
        # Study-only control. Both candidates share the same reduced-train checkpoint.
        scratch = Model("regression", model.meta["paths"], [], x, y,
                        hidden=24, seed=42, learning_rate=.003, batch_size=128)
        scratch.meta.update(profile="B", target_unit="minutes")
        scratch.fit(x, y, 15)
        plain[held] = scratch.predict(train.x[held])
        candidate, _, _ = continue_b(scratch, x, y)
        native[held] = candidate.predict(train.x[held])
    baseline = bearing_metrics(plain, train.y, groups)
    proposed = bearing_metrics(native, train.y, groups)
    return {
        "scope": "official_training_only_leave_one_bearing_out_with_fold_specific_parents",
        "purpose": "stress test methodology with labels/private device metadata excluded from all forward and fit inputs",
        "baseline": baseline, "proposal": proposed, "group_gate": bearing_gate(baseline, proposed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cold-bearing-stress", action="store_true")
    args = parser.parse_args()
    verify_inputs("B", ROOT)
    data = ROOT / "data/B"
    parent_path = data / "checkpoint.npz"
    parent = Model.load(parent_path)
    train_path, val_path = data / "train.jsonl", data / "validation.jsonl"
    train = rows_dataset(host_projection(train_path), parent)
    val = rows_dataset(host_projection(val_path), parent)
    # Only offline diagnostics and the explicitly segregated historical B2 control use bearing metadata.
    raw_train, groups_train = load_bearings(train_path, parent)
    raw_val, groups_val = load_bearings(val_path, parent)
    verify_parent(parent, "B", train)
    verify_split(raw_train, raw_val)
    for projected, raw in ((train, raw_train), (val, raw_val)):
        if (projected.ids != raw.ids or not np.array_equal(projected.x, raw.x)
                or not np.array_equal(projected.y, raw.y) or projected.groups):
            raise ValueError("SDK projection changed authorized train or validation values")
    if set(train.ids) & set(val.ids):
        raise ValueError("Projected training and validation IDs overlap")

    out = args.out.resolve()
    out.relative_to(ROOT / "artifacts")
    out.mkdir(parents=True, exist_ok=False)
    static = evaluate(parent, val, groups_val)
    plan = {"action": "retrain", "epochs": 5, "learning_rate": .001, "cw_power": .5}
    (legacy, legacy_losses), sdk_times = timed(lambda: execute_plan(parent, train, plan, float("inf")))
    b2_weights = bearing_weights(groups_train, .5)

    def group_control():
        b2 = Model.load(parent_path)
        b2.meta["learning_rate"] = .001
        for _ in range(5):
            fit_weighted_bearing_epoch(b2, train, b2_weights)
        return b2

    b2, group_times = timed(group_control)
    previous = ROOT / "artifacts/b-phase1-20261123T142953-3f0ddb42/B2-balanced/checkpoint.npz"
    old_b2 = Model.load(previous)
    if not np.allclose(old_b2.predict(val.x), b2.predict(val.x), atol=1e-9, rtol=0):
        raise ValueError("Reimplemented grouped control differs from prior B2")
    (candidate, trace, fit), candidate_times = timed(lambda: continue_b(parent, train.x, train.y))
    evaluated = evaluate(candidate, val, groups_val, reference=static)
    candidate_file = out / "checkpoint.npz"
    candidate.save(candidate_file)
    reread = Model.load(candidate_file)
    if not np.array_equal(candidate.predict(val.x), reread.predict(val.x)):
        raise ValueError("Candidate differs after round-tripping its native checkpoint")

    direct = {
        "static": static,
        "sdk_plain_adam5": {**evaluate(legacy, val, groups_val, reference=static), "times": sdk_times,
                           "plan": plan, "losses": legacy_losses},
        "prior_b2_group_balanced_adam5": {**evaluate(b2, val, groups_val, reference=static),
                                         "times": group_times, "reproduced_checkpoint_sha256": digest(previous)},
        "host_projection_residual": {**evaluated, "times": candidate_times, "fit": fit, "trace": trace},
    }
    current = parent
    c_metrics = static["host"]
    checks = []
    for round_index in range(1, 11):
        proposed, _, details = continue_b(current, train.x, train.y)
        stats = measure_b(proposed.predict(val.x), val.y)
        promotion = promote_b(static["host"], c_metrics, stats)
        checks.append({
            "round": round_index, "adopted_by_local_gate": promotion["pass"],
            "candidate": stats, "promotion": promotion, "fit": details,
        })
        if promotion["pass"]:
            current, c_metrics = proposed, stats
    result = {
        "scope": "official_public_only_no_hidden_tuning",
        "train_columns": ["id", "inputs", "answer"],
        "candidate_fit_contract": "flattened inputs and training RUL targets only",
        "parent_sha256": digest(parent_path),
        "training_sha256": digest(train_path),
        "validation_sha256": digest(val_path),
        "checkpoint_sha256": digest(candidate_file),
        "matched_controls": direct,
        "gate_vs_static": promote_b(static["host"], static["host"], evaluated["host"]),
        "local_group_gate_vs_previous": bearing_gate(
            direct["prior_b2_group_balanced_adam5"]["offline"], evaluated["offline"]
        ),
        "simulated_rounds": checks,
    }
    if args.cold_bearing_stress:
        result["cold_training_bearing_stress"] = cold_bearing_stress(parent, train, groups_train)
    write_json(out / "result.json", result)
    for name, settings in direct.items():
        stats = settings["host"]
        print(name, f"RMSE/MAE {stats['overall']['rmse']:.4f}/{stats['overall']['mae']:.4f}",
              f"near RMSE/P95 {stats['near_failure']['rmse']:.4f}/{stats['near_failure']['overestimate_p95']:.4f}",
              f"group mean {settings['offline']['bearing_mean_rmse']:.4f}")
    print("Simulation adopted only at", [r["round"] for r in checks if r["adopted_by_local_gate"]])
    print("Result:", out / "result.json")


if __name__ == "__main__":
    main()
