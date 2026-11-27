"""Check bounded C checkpoint restoration and joint promotion conditions."""

import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from zhixun.c_boost_runtime import CAP_CYCLES, HEAD_KEY, boost_checks, enable_bounded_boost, fit_bounded_boost
from zhixun.contest_next_runtime import load_model
from zhixun.vendor.model import Model


class CBoundedBoostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(37)
        cls.x = rng.normal(size=(2300, 4))
        cls.y = 80. + 44. * np.tanh(cls.x[:, 2])
        cls.base = Model("regression", ["a", "b", "c", "d"], [], cls.x, cls.y)
        cls.base.meta["profile"] = "C"
        cls.extended, cls.audit = fit_bounded_boost(cls.base, cls.x, cls.y, deadline=math.inf)

    def test_serialized_checkpoint_preserves_native_predictions_and_ancestry(self):
        original = self.base.predict(self.x)
        prediction = self.extended.predict(self.x)
        self.assertNotIn(HEAD_KEY, self.base.meta)
        self.assertGreater(np.max(np.abs(original - prediction)), 2.)
        self.assertLessEqual(np.max(np.abs(original - prediction)), CAP_CYCLES + 1e-12)
        self.assertEqual(self.audit["training_rows"], len(self.y))
        for attribute in ("params", "first", "second"):
            for name, values in getattr(self.base, attribute).items():
                np.testing.assert_array_equal(values, getattr(self.extended, attribute)[name])
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "checkpoint.npz"
            self.extended.save(checkpoint)
            restored = load_model(checkpoint)
            np.testing.assert_array_equal(restored.predict(self.x), prediction)
            for i in (0, 100, 721, 2299):
                self.assertAlmostEqual(restored.predict(self.x[i:i + 1])[0], prediction[i], places=11)

    def test_rejects_state_with_wrong_checksum_and_deadline(self):
        tampered = copy.deepcopy(self.base)
        tampered.meta[HEAD_KEY] = {**self.extended.meta[HEAD_KEY], "sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "residual checkpoint"):
            enable_bounded_boost(tampered)
        with self.assertRaises(TimeoutError):
            fit_bounded_boost(self.base, self.x, self.y, deadline=0.)

    def test_nasa_and_near_failure_protection(self):
        before = {
            "overall": {"rmse": 50., "mae": 36., "nasa_reference_sum": 2e9, "overestimate_p95": 70.},
            "lifetime": {"0-50": {"rmse": 21., "overestimate_p95": 30.}},
        }
        after = copy.deepcopy(before)
        after["overall"]["rmse"] = 49.
        self.assertTrue(all(boost_checks(before, after).values()))
        after["overall"]["nasa_reference_sum"] *= 1.02
        after["lifetime"]["0-50"]["overestimate_p95"] += .1
        rejected = boost_checks(before, after)
        self.assertFalse(rejected["nasa_reference_sum"])
        self.assertFalse(rejected["near_failure_overestimate_p95"])
        after["lifetime"]["0-50"] = None
        self.assertFalse(boost_checks(before, after)["near_failure_observed"])
