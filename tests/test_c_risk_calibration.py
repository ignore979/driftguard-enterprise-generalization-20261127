import time
import unittest
import numpy as np
from zhixun.c_boost_runtime import BoundedBoostModel, CAP_CYCLES, SOFT_SCALE
from zhixun.c_risk_calibration import _risk_values, risk_calibrate
from zhixun.vendor.model import Model


class FrozenBooster:
    def predict(self, x, num_threads=1):
        return np.full(len(x), 20.)


class CReadoutCalibrationTests(unittest.TestCase):
    def test_risk_audit_uses_full_persisted_boost_prediction(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(240, 4))
        y = np.maximum(0, 50 + x[:, 0] * 35)
        model = Model('regression', [str(i) for i in range(4)], [], x, y,
                      hidden=8, seed=42, learning_rate=.001, batch_size=32)
        model.meta['profile'] = 'C'
        model.fit(x, y, 3)
        model.__class__ = BoundedBoostModel
        model.booster = FrozenBooster()
        before = model.predict(x)
        near = y < 50
        tail = max(float(np.quantile((before-y)[near], .9)), 0.)
        initial_risk = _risk_values(before, y, near, tail)
        audit = risk_calibrate(model, x, y, time.monotonic()+20)
        actual_risk = _risk_values(model.predict(x), y, near, tail)
        np.testing.assert_allclose(actual_risk-initial_risk, audit['training_only_risk_change'], atol=1e-7)
        self.assertTrue(np.all(actual_risk <= initial_risk+1e-7))


if __name__ == '__main__':
    unittest.main()
