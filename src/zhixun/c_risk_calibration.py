"""Multi-objective trust-region calibration of the C checkpoint readout."""

from __future__ import annotations

from time import monotonic

import numpy as np

from zhixun.vendor.model import Model


def _risk_values(raw, y, near, near_tail):
    error = np.maximum(raw, 0) - y
    exponent = np.where(error > 0, error / 10, -error / 13)
    return np.array((
        np.mean(error ** 2),
        np.mean(np.abs(error)),
        np.mean(np.expm1(exponent)),
        np.mean(error[near] ** 2),
        np.mean(np.maximum(error[near] - near_tail, 0)),
    ))


def _simplex(vector):
    values = np.sort(vector)[::-1]
    excess = (np.cumsum(values) - 1.0) / np.arange(1, len(values) + 1)
    index = np.flatnonzero(values > excess)[-1]
    return np.maximum(vector - excess[index], 0.0)


def _common_descent(gradients, fisher):
    """Find the shortest convex combination of natural gradients."""
    natural = np.linalg.solve(fisher, gradients.T)
    gram = gradients @ natural
    scale = np.sqrt(np.maximum(gram.diagonal(), 1e-12))
    natural /= scale
    gram /= scale[:, None] * scale[None, :]
    rate = 1.0 / max(float(np.linalg.norm(gram, ord=2)), 1e-6)
    mix = np.full(len(gradients), 1.0 / len(gradients))
    for _ in range(60):
        mix = _simplex(mix - rate * (gram @ mix))
    return -natural @ mix, mix


def risk_calibrate(model: Model, x: np.ndarray, y: np.ndarray, deadline: float) -> dict:
    """Apply small readout updates using only gradients and gates on official train rows."""
    near = y < 50.0
    if near.sum() < 8 or (~near).sum() < 8:
        return {"accepted_steps": 0, "reason": "insufficient_tail_support"}
    if monotonic() >= deadline:
        raise TimeoutError("C risk calibration budget elapsed")
    hidden, raw = model.forward(model.normalized(x))
    basis = np.column_stack((hidden, np.ones(len(x))))
    del hidden
    target_scale = model.meta["target_scale"]
    reference = raw[:, 0] * target_scale + model.meta["target_mean"]
    # A persisted residual head contributes to actual predictions. Its contribution
    # stays fixed while the native MLP readout is calibrated.
    if hasattr(model, 'booster'):
        from zhixun.c_boost_runtime import CAP_CYCLES, SOFT_SCALE
        correction = CAP_CYCLES * np.tanh(model.booster.predict(
            model.normalized(x).astype(np.float32), num_threads=1) / SOFT_SCALE)
    else:
        correction = np.zeros(len(y))

    def output(delta):
        return np.maximum(np.maximum(reference + delta, 0) + correction, 0)

    near_error = (output(0.) - y)[near]
    near_tail = max(float(np.quantile(near_error, .9)), 0.0)
    reference_risk = _risk_values(output(0.), y, near, near_tail)
    current_risk = reference_risk
    fisher = basis.T @ basis / len(y)
    fisher.flat[:: len(fisher) + 1] += .025
    fit = np.zeros(basis.shape[1])
    shift = np.zeros(len(y))
    steps = []
    for _ in range(3):
        if monotonic() >= deadline:
            raise TimeoutError("C risk calibration budget elapsed")
        raw_now = reference + shift
        error = output(shift) - y
        exponent = np.where(error > 0, error / 10, -error / 13)
        clipped = np.minimum(exponent, np.quantile(exponent, .998))
        nasa_derivative = np.exp(clipped - clipped.max()) * np.where(error > 0, .1, -1.0 / 13)
        derivatives = np.column_stack((
            error, error / np.sqrt(error ** 2 + 25), nasa_derivative,
            near * error, near * np.maximum(error - near_tail, 0),
        ))
        derivatives[(raw_now <= 0) | (output(shift) <= 0)] = 0
        gradients = derivatives.T @ basis / len(y)
        direction, mix = _common_descent(gradients, fisher)
        projected = basis @ direction
        if not np.isfinite(projected).all() or not np.any(projected):
            break
        trust = min(
            1.0 / max(np.sqrt(np.mean(projected ** 2)), 1e-12),
            4.0 / max(np.max(np.abs(projected)), 1e-12),
            12.0 / max(np.sum(np.abs(direction)), 1e-12),
        )
        for fraction in (1.0, .5, .25, .125):
            proposal = shift + projected * (fraction * trust)
            risk = _risk_values(output(proposal), y, near, near_tail)
            if np.all(risk <= current_risk + 1e-10) and risk[0] < current_risk[0] - 1e-8:
                fit += direction * (fraction * trust)
                shift, current_risk = proposal, risk
                steps.append({"fraction": fraction, "gradient_mixture": mix.tolist()})
                break
        else:
            break
    model.params["w2"][:, 0] += fit[:-1] / target_scale
    model.params["b2"][0] += fit[-1] / target_scale
    model.validate()
    return {
        "accepted_steps": len(steps), "steps": steps,
        "training_only_risk_change": (current_risk - reference_risk).tolist(),
        "risk_order": ["mse", "mae", "nasa_reference_mean", "near_mse", "near_tail_excess"],
        "rms_change_cycles": float(np.sqrt(np.mean(shift ** 2))),
        "max_change_cycles": float(np.max(np.abs(shift))),
    }
