"""Verify native selected checkpoints and inspect C robustness on public data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from run_c_next import PRIOR, ROOT, evaluate, np, summary

from zhixun.contest_runtime import predict, rows_dataset
from zhixun.data import digest, load_dataset, verify_inputs, write_json
from zhixun.vendor.model import Model


def cluster_intervals(candidate, prior, targets, membership):
    """Paired exploratory intervals, resampling validation engines as clusters."""
    cand_error, prior_error = candidate - targets, prior - targets
    near = targets < 50
    group_count = int(membership.max()) + 1

    def sums(values):
        return np.bincount(membership, weights=values, minlength=group_count)

    def asymmetric(error):
        return np.expm1(np.where(error > 0, error / 10, -error / 13))

    n, n_near = sums(np.ones(len(targets))), sums(near)
    candidate_sq, prior_sq = sums(cand_error ** 2), sums(prior_error ** 2)
    near_cand_sq, near_prior_sq = sums(near * cand_error ** 2), sums(near * prior_error ** 2)
    abs_delta = sums(np.abs(cand_error) - np.abs(prior_error))
    nasa_delta = sums(asymmetric(cand_error) - asymmetric(prior_error))
    sampled = np.random.default_rng(3304).integers(group_count, size=(1500, group_count))
    obs, near_obs = n[sampled].sum(axis=1), n_near[sampled].sum(axis=1)
    values = {
        "rmse": np.sqrt(candidate_sq[sampled].sum(axis=1) / obs)
        - np.sqrt(prior_sq[sampled].sum(axis=1) / obs),
        "mae": abs_delta[sampled].sum(axis=1) / obs,
        "near_rmse": np.sqrt(near_cand_sq[sampled].sum(axis=1) / near_obs)
        - np.sqrt(near_prior_sq[sampled].sum(axis=1) / near_obs),
        "nasa_reference_per_sample": nasa_delta[sampled].sum(axis=1) / obs,
    }
    return {key: np.quantile(v, [.025, .975]).tolist() for key, v in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="+", type=Path)
    args = parser.parse_args()
    if os.environ.get("CONTEST_ARTIFACT_PATH"):
        parser.error("Clear CONTEST_ARTIFACT_PATH to test each explicitly selected artifact")
    verify_inputs("C", ROOT)
    val = ROOT / "data/C/validation.jsonl"
    data = load_dataset(val, Model.load(PRIOR), "C")
    with val.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    subsets = np.array([row["meta"]["source_subset"] for row in rows])
    groups = [json.dumps([row["meta"]["source_subset"], row["meta"]["unit"]]) for row in rows]
    unique_groups, memberships = np.unique(groups, return_inverse=True)
    projected = rows_dataset(({key: row[key] for key in ("id", "inputs", "answer")} for row in rows), Model.load(PRIOR))
    if not (data.ids == projected.ids and np.array_equal(data.x, projected.x)
            and np.array_equal(data.y, projected.y)):
        raise ValueError("Public SDK projection differs from the verified archive")
    prior = Model.load(PRIOR)
    base = evaluate(prior, data.x, data.y, subsets)
    expected_base = prior.predict(data.x)
    for experiment in args.experiments:
        result = json.loads((experiment / "result.json").read_text(encoding="utf-8"))
        checkpoint = Path(result["selected_path"])
        if digest(checkpoint) != result["selected_sha256"]:
            raise ValueError("Selected checkpoint digest differs from experiment")
        model = Model.load(checkpoint)
        expected = model.predict(data.x)
        actual = np.array([
            predict(SimpleNamespace(task="regression", inputs=row["inputs"]), checkpoint.parent)["value"]
            for row in rows
        ])
        delta = float(np.max(np.abs(expected - actual)))
        if delta > 1e-9:
            raise ValueError("Per-row native predictions differ from batch validation")
        selected = evaluate(model, data.x, data.y, subsets)
        write_json(experiment / "robustness.json", {
            "scope": "exploratory on the reused official public C panel",
            "runtime_parity_rows": len(rows), "runtime_max_abs_delta": delta,
            "engine_clusters": len(unique_groups),
            "paired_cluster_bootstrap_95_percent_delta_vs_prior": (
                cluster_intervals(expected, expected_base, data.y, memberships)
            ),
            "prior": base,
            "selected": selected,
            "selected_checkpoint_sha256": digest(checkpoint),
        })
        print(experiment.name, delta, summary(selected), flush=True)


if __name__ == "__main__":
    main()
