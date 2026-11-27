"""Bounded C continuation with training-only residual and tail objectives."""

from __future__ import annotations

import copy
import math
from time import monotonic

import numpy as np

from zhixun.c_model import condition_residual, engine_weights, fit_epoch
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.c_round_model import KNOWN_REGIMES, OPERATING_SETTING, continue_c
from zhixun.vendor.model import Model


STRATEGIES = ("balanced_tail", "readout_tail", "balanced_readout", "dual_tail", "asymmetric_readout", "guarded_readout")


def _regime_weights(parent: Model, x: np.ndarray) -> tuple[np.ndarray, list[int]]:
    paths = parent.meta["paths"]
    if OPERATING_SETTING not in paths or sum('"sensors"' in path for path in paths) < 3:
        return np.ones(len(x)), []
    condition = x[:, paths.index(OPERATING_SETTING)]
    rounded = np.rint(condition)
    supported = set(rounded.tolist())
    if not 2 <= len(supported) <= 6 or not supported <= KNOWN_REGIMES:
        return np.ones(len(x)), []
    if np.max(np.abs(condition - rounded)) > .05:
        return np.ones(len(x)), []
    regimes = rounded.astype(np.int64)
    weights = engine_weights(np.zeros_like(regimes), regimes)
    return weights, sorted(set(regimes.tolist()))


def _long_target_weights(y: np.ndarray) -> np.ndarray:
    # Longer RUL is rare. A bounded ramp keeps it represented without letting
    # extreme targets dominate the entire round.
    return 1.0 + .25 * np.clip((y - 200.0) / 125.0, 0.0, 1.0)


def _refit_readout(model: Model, x: np.ndarray, y: np.ndarray, weights: np.ndarray,
                   deadline: float, *, asymmetric: bool) -> dict:
    """Fit a trust-region step in the output layer without altering hidden states."""
    if monotonic() >= deadline:
        raise TimeoutError("C readout budget elapsed")
    hidden, logits = model.forward(model.normalized(x))
    basis = np.column_stack((hidden, np.ones(len(x))))
    del hidden
    scale = model.meta["target_scale"]
    target = (y - model.meta["target_mean"]) / scale
    residual = target - logits[:, 0]
    coefficient = np.zeros(basis.shape[1])
    for _ in range(3):
        if monotonic() >= deadline:
            raise TimeoutError("C readout budget elapsed")
        error = basis @ coefficient - residual
        tail = np.where((y < 50) & (error > 0), 1.20, 1.0)
        if asymmetric:
            # Cap the leverage of large negative errors; the exponential
            # reference itself has enough leverage to destabilize least squares.
            severe = np.clip((-error * scale - 75.0) / 45.0, 0.0, 2.0)
            tail += .09 * np.expm1(severe)
        fit_weights = weights * tail
        weighted = basis * fit_weights[:, None]
        gram = weighted.T @ basis
        gram.flat[:: len(gram) + 1] += .035 * fit_weights.sum()
        coefficient = np.linalg.solve(gram, weighted.T @ residual)
    delta = basis @ coefficient * scale
    rms = float(np.sqrt(np.mean(np.square(delta))))
    maximum = float(np.max(np.abs(delta)))
    # Keep inherited Adam moments usable after a small closed-form output step.
    fraction = min(.65, 4.0 / max(rms, 1e-12), 12.0 / max(maximum, 1e-12))
    model.params["w2"][:, 0] += coefficient[:-1] * fraction
    model.params["b2"][0] += coefficient[-1] * fraction
    model.validate()
    return {"used_fraction": fraction, "rms_cycles": fraction * rms, "max_cycles": fraction * maximum,
            "asymmetric_underestimation": asymmetric}


def continue_c_next(
    parent: Model, x: np.ndarray, y: np.ndarray, *, epochs: int, learning_rate: float,
    strategy: str = "balanced_tail", deadline: float = math.inf,
) -> tuple[Model, list[float], dict]:
    """Continue a copied CPU checkpoint using only SDK training features/labels."""
    if strategy not in STRATEGIES:
        raise ValueError("Unsupported C continuation strategy")
    if (parent.meta.get("profile") != "C" or type(epochs) is not int or not 1 <= epochs <= 10
            or not math.isfinite(learning_rate) or not 0 < learning_rate <= .001
            or x.ndim != 2 or x.shape[1] != len(parent.meta["paths"])
            or y.shape != (len(x),) or not len(y) or not np.isfinite(y).all()
            or np.any(y < 0) or not np.isfinite(x).all()):
        raise ValueError("Invalid inputs for C continuation")
    if monotonic() >= deadline:
        raise TimeoutError("C round training budget elapsed")
    weights, regimes = _regime_weights(parent, x)
    if strategy == "dual_tail":
        long_weights = 1.0 + .85 * np.clip((y - 230.0) / 110.0, 0.0, 1.0)
        near_weight, tail_weight = 1.11, .003
    else:
        long_weights = _long_target_weights(y)
        near_weight, tail_weight = 1.18, .015
    fit_weights = weights * long_weights
    fit_weights /= fit_weights.mean()
    if strategy in ("readout_tail", "asymmetric_readout", "guarded_readout") and regimes:
        model, losses, audit = continue_c(
            parent, x, y, epochs=epochs, learning_rate=learning_rate,
            strategy="condition", deadline=deadline,
        )
    else:
        model = copy.deepcopy(parent)
        audit = {"migration": "none", "regimes": regimes}
        if not regimes:
            audit["migration"] = "single_or_unrecognized_regime"
        elif "regime_residual" in parent.meta:
            audit["migration"] = "reuse_parent_condition_basis"
        elif parent.meta["hidden"] + 16 * len(regimes) <= 128:
            model, delta = condition_residual(parent, x, y, weights)
            audit.update(migration="condition_residual", migration_max_abs_cycles=delta)
        else:
            audit["migration"] = "width_limit"
        model.meta["learning_rate"] = float(learning_rate)
        losses = []
        for _ in range(epochs):
            if monotonic() >= deadline:
                raise TimeoutError("C round training budget elapsed")
            losses.append(fit_epoch(model, x, y, fit_weights, near_weight=near_weight, tail_weight=tail_weight))
    if strategy in ("readout_tail", "balanced_readout", "asymmetric_readout"):
        audit["readout"] = _refit_readout(
            model, x, y, fit_weights, deadline, asymmetric=(strategy == "asymmetric_readout"),
        )
    if strategy == "guarded_readout":
        audit["risk_calibration"] = risk_calibrate(model, x, y, deadline)
    if monotonic() >= deadline:
        raise TimeoutError("C round overran its training budget")
    steps = epochs * math.ceil(len(y) / parent.meta["batch_size"])
    if (model.meta["epochs"] - parent.meta["epochs"] != epochs
            or model.meta["steps"] - parent.meta["steps"] != steps
            or not np.array_equal(model.mean, parent.mean)
            or not np.array_equal(model.scale, parent.scale)
            or model.meta["target_mean"] != parent.meta["target_mean"]
            or model.meta["target_scale"] != parent.meta["target_scale"]):
        raise ValueError("C continuation failed checkpoint ancestry validation")
    audit.update(strategy=strategy, architecture=model.meta["hidden"], complete_epochs=len(losses))
    return model, losses, audit
