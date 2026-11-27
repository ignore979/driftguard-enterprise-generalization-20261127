"""Exercise the B runtime contract with the official CPU checkpoint and training split."""

import json
import unittest

import numpy as np

from zhixun.b_round_model import continue_b, measure_b, promote_b
from zhixun.contest_runtime import rows_dataset
from zhixun.data import ROOT
from zhixun.vendor.model import Model


class BRoundModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / "data/B"
        cls.parent = Model.load(source / "checkpoint.npz")
        with (source / "train.jsonl").open(encoding="utf-8") as file:
            cls.data = rows_dataset(
                ({key: row[key] for key in ("id", "inputs", "answer")}
                 for row in map(json.loads, file)),
                cls.parent,
            )

    def test_host_only_continuation_keeps_parent_segments_and_native_counters(self):
        parent = self.parent
        visible = self.data
        candidate, trace, audit = continue_b(parent, visible.x, visible.y)
        n = parent.meta["hidden"]
        self.assertFalse(visible.groups)
        self.assertTrue(trace)
        self.assertEqual(len(trace), audit["solver_iterations"])
        self.assertLessEqual(audit["migration_max_abs_minutes"], 1e-10)
        self.assertEqual(audit["adam_epochs_completed"], 0)
        self.assertEqual(candidate.meta["epochs"], parent.meta["epochs"])
        self.assertEqual(candidate.meta["steps"], parent.meta["steps"])
        np.testing.assert_array_equal(candidate.mean, parent.mean)
        np.testing.assert_array_equal(candidate.scale, parent.scale)
        for old, new in ((parent.params, candidate.params), (parent.first, candidate.first),
                         (parent.second, candidate.second)):
            np.testing.assert_array_equal(new["w1"][:, :n], old["w1"])
            np.testing.assert_array_equal(new["b1"][:n], old["b1"])
            np.testing.assert_array_equal(new["w2"][:n], old["w2"])
            np.testing.assert_array_equal(new["b2"], old["b2"])
        self.assertFalse(np.array_equal(candidate.predict(visible.x), parent.predict(visible.x)))
        repeated, _, audit = continue_b(candidate, visible.x, visible.y)
        self.assertEqual(audit["migration"], "reuse_b_projection_basis")
        np.testing.assert_array_equal(repeated.predict(visible.x), candidate.predict(visible.x))

    def test_expired_budget_does_not_mutate_parent(self):
        before = self.parent.predict(self.data.x)
        with self.assertRaises(TimeoutError):
            continue_b(self.parent, self.data.x, self.data.y, deadline=0)
        np.testing.assert_array_equal(self.parent.predict(self.data.x), before)

    def test_invalid_experiment_regularizers_are_rejected(self):
        for recipe in ({'penalty': 0}, {'penalty': float('nan')}, {'multiplier': .5}, {'multiplier': float('inf')}):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                continue_b(self.parent, self.data.x, self.data.y, **recipe)

    def test_gate_keeps_origin_near_failure_limit_and_accepts_no_equal_round(self):
        y = np.array([85., 200., 300.])
        static = measure_b([89., 210., 200.], y)
        safer = measure_b([87., 188., 250.], y)
        near_failure_worse = measure_b([93., 199., 302.], y)
        self.assertTrue(promote_b(static, static, safer)["pass"])
        self.assertFalse(promote_b(static, safer, safer)["pass"])
        self.assertFalse(promote_b(static, safer, near_failure_worse)["pass"])

    def test_gate_uses_overestimate_tail_if_public_panel_has_no_near_failure(self):
        y = np.array([110., 200., 300.])
        static = measure_b([114., 210., 200.], y)
        safer = measure_b([113., 207., 275.], y)
        worse_tail = measure_b([109., 213., 298.], y)
        self.assertIsNone(static["near_failure"])
        self.assertTrue(promote_b(static, static, safer)["pass"])
        self.assertFalse(promote_b(static, safer, worse_tail)["pass"])
