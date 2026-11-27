import tempfile
import unittest
from pathlib import Path
from time import monotonic

import numpy as np

from zhixun.c_next import STRATEGIES, continue_c_next
from zhixun.c_risk_calibration import _common_descent
from zhixun.c_round_model import OPERATING_SETTING
from zhixun.vendor.model import Model


class CNextTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.x = np.column_stack((np.repeat([0.0, 10.0], 12), rng.normal(size=(24, 3))))
        self.y = np.linspace(0, 320, len(self.x))
        self.parent = Model(
            "regression",
            [OPERATING_SETTING, *(f'[["key","sensors"],["index",{i}]]' for i in range(3))],
            [], self.x, self.y, hidden=5, batch_size=8,
        )
        self.parent.meta["profile"] = "C"

    def test_strategy_continues_parent_and_preserves_native_prediction(self):
        baseline = self.parent.predict(self.x)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            for strategy in STRATEGIES:
                with self.subTest(strategy=strategy):
                    artifact = Path(temporary) / f"{strategy}.npz"
                    model, losses, audit = continue_c_next(
                        self.parent, self.x, self.y, epochs=2, learning_rate=.0003, strategy=strategy,
                    )
                    self.assertEqual(len(losses), 2)
                    self.assertEqual(audit["architecture"], 37)
                    self.assertEqual(model.meta["epochs"], 2)
                    self.assertEqual(model.meta["steps"], 6)
                    self.assertEqual(self.parent.meta["steps"], 0)
                    self.assertEqual(self.parent.meta["hidden"], 5)
                    np.testing.assert_array_equal(self.parent.predict(self.x), baseline)
                    np.testing.assert_array_equal(model.mean, self.parent.mean)
                    model.save(artifact)
                    reloaded = Model.load(artifact)
                    np.testing.assert_array_equal(reloaded.predict(self.x), model.predict(self.x))
                    per_row = np.array([reloaded.predict(row[None, :])[0] for row in self.x])
                    np.testing.assert_allclose(per_row, model.predict(self.x), atol=1e-10, rtol=1e-12)

    def test_unknown_regime_does_not_migrate(self):
        x = self.x.copy()
        x[-1, 0] = 999
        model, _, audit = continue_c_next(self.parent, x, self.y, epochs=1, learning_rate=.0005)
        self.assertEqual(model.meta["hidden"], self.parent.meta["hidden"])
        self.assertEqual(audit["migration"], "single_or_unrecognized_regime")

    def test_reduced_sensor_projection_can_use_readout_without_migration(self):
        x = self.x[:, [0, 1, 2]]
        parent = Model("regression", self.parent.meta["paths"][:3], [], x, self.y, hidden=5, batch_size=8)
        parent.meta["profile"] = "C"
        model, losses, audit = continue_c_next(
            parent, x, self.y, epochs=1, learning_rate=.0005, strategy="readout_tail",
        )
        self.assertEqual(model.meta["hidden"], parent.meta["hidden"])
        self.assertEqual(len(losses), 1)
        self.assertEqual(audit["migration"], "single_or_unrecognized_regime")
        self.assertIn("readout", audit)

    def test_minimum_norm_gradient_mixture_descends_both_objectives(self):
        direction, mixture = _common_descent(np.eye(2), np.eye(2))
        np.testing.assert_allclose(mixture, [.5, .5])
        np.testing.assert_allclose(direction, [-.5, -.5])

    def test_invalid_target_and_expired_budget_are_rejected(self):
        with self.assertRaises(ValueError):
            continue_c_next(self.parent, self.x, -self.y, epochs=1, learning_rate=.001)
        with self.assertRaises(ValueError):
            continue_c_next(self.parent, self.x, self.y, epochs=1, learning_rate=.01)
        with self.assertRaises(TimeoutError):
            continue_c_next(
                self.parent, self.x, self.y, epochs=1, learning_rate=.001, deadline=monotonic() - 1,
            )


if __name__ == "__main__":
    unittest.main()
