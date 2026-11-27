"""Compare capped C residual recipes with frozen real LightGBM correction."""

from __future__ import annotations
from datetime import UTC, datetime
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from run_c_boost_study import ROOT, features, lgb, np, summary, load_dataset, verify_inputs, verify_split, Model, write_json

BASE = ROOT / "artifacts/c-host-20261124T015915-aa10/C-SDK-real-Sampler/checkpoint.npz"
BOOST = ROOT / "artifacts/c-study-boost-20261124T114238-8ee9/residual-plain/residual.txt"
ARMS = ("weighted-small", "soft-symmetric", "bounded-asymmetric", "healthy-uplift", "ridge-readout")


def correction(recipe, base, raw):
    if recipe == "weighted-small":
        return .1 * raw
    if recipe == "soft-symmetric":
        return 12. * np.tanh(raw / 28.)
    if recipe == "bounded-asymmetric":
        return np.where(raw > 0., 16. * np.tanh(raw / 28.), 5. * np.tanh(raw / 28.))
    # Use the parent's prediction to reduce downward revision in the high-RUL range.
    taper = np.clip(1. - base / 150., 0., 1.)
    return np.where(raw > 0., 20. * np.tanh(raw / 26.), 9. * taper * np.tanh(raw / 20.))


def run():
    verify_inputs("C", ROOT)
    parent = Model.load(BASE)
    tr, va = [load_dataset(ROOT / "data/C" / file, parent, "C") for file in ("train.jsonl", "validation.jsonl")]
    verify_split(tr, va)
    raw_train_pred, raw_valid_pred = parent.predict(tr.x), parent.predict(va.x)
    booster = lgb.Booster(model_file=str(BOOST))
    xt, xv = features(tr.x, parent), features(va.x, parent)
    rt = booster.predict(xt, num_threads=1)
    rv = booster.predict(xv, num_threads=1)
    study = ROOT / "artifacts" / f"c-study-bounded-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    study.mkdir()
    config = {"scope": "C official public projection only", "candidates": list(ARMS),
              "validation_used_for_fit": False, "tree_train": "prior fixed train-only residual-plain"}
    write_json(study / "registration.json", config)
    print("STUDY", study, flush=True)
    for recipe in ARMS:
        start = time.perf_counter()
        directory = study / recipe
        directory.mkdir()
        if recipe == "ridge-readout":
            h, _ = parent.forward(xt.astype(np.float64))
            h = np.column_stack((h, np.ones(len(h))))
            target = correction("healthy-uplift", raw_train_pred, rt)
            gram = h.T @ h
            gram.flat[::len(gram)+1] += .0005*len(h)
            coef = np.linalg.solve(gram, h.T @ target)
            candidate = Model.load(BASE)
            scale = candidate.meta["target_scale"]
            candidate.params["w2"][:, 0] += coef[:-1] / scale
            candidate.params["b2"][0] += coef[-1] / scale
            candidate.validate()
            candidate.save(directory / "checkpoint.npz")
            predicted = candidate.predict(va.x)
        else:
            predicted = np.maximum(0., raw_valid_pred + correction(recipe, raw_valid_pred, rv))
        result = summary(predicted, va.y)
        index = {f"{stage}/{metric}": val for stage, row in result.items()
                 for metric, val in row.items() if isinstance(val, (int,float))}
        index["train/wall_seconds"] = time.perf_counter()-start
        metrics = {"metrics": result, "publish_configuration": {**config, "recipe": recipe},
                   "publish_metrics": [{"step": 1, "metrics": index}]}
        write_json(directory / "result.json", metrics)
        print(recipe, result, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/publish_enterprise_runs.py"), str(study)],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    run()
