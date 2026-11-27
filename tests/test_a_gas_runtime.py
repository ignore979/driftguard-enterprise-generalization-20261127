import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from zhixun.a_gas_runtime import HEAD_KEY, enable_gas_head, fit_gas_head, gas_promotion
from zhixun.data import ROOT, load_dataset
from zhixun.vendor.model import Model


class GasReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ROOT / "data"
        if not (cls.data / "A" / "checkpoint.npz").is_file():
            raise unittest.SkipTest("Organizer A inputs are required")
        cls.parent = Model.load(cls.data / "A" / "checkpoint.npz")
        cls.train = load_dataset(cls.data / "A" / "train.jsonl", cls.parent, "A")
        cls.validation = load_dataset(cls.data / "A" / "validation.jsonl", cls.parent, "A")

    def test_checkpoint_roundtrip_keeps_parent_arrays_and_probabilities(self):
        trained, audit = fit_gas_head(copy.deepcopy(self.parent), self.train.x, self.train.y)
        self.assertEqual(audit["fit"], "trained")
        self.assertNotIn(HEAD_KEY, self.parent.meta)
        old_meta = {key: value for key, value in trained.meta.items() if key != HEAD_KEY}
        self.assertEqual(old_meta, self.parent.meta)
        for key in ("params", "first", "second"):
            for name, values in getattr(self.parent, key).items():
                np.testing.assert_array_equal(getattr(trained, key)[name], values)
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / "checkpoint.npz"
            trained.save(path)
            restored = enable_gas_head(Model.load(path))
        probabilities = restored.predict(self.validation.x)
        np.testing.assert_allclose(probabilities, trained.predict(self.validation.x), atol=1e-13, rtol=0)
        np.testing.assert_allclose(probabilities.sum(1), 1., atol=1e-13, rtol=0)

    def test_relative_branch_is_invariant_to_row_gain(self):
        candidate, _ = fit_gas_head(copy.deepcopy(self.parent), self.train.x, self.train.y)
        x = self.validation.x[:32]
        gain = np.linspace(.25, 4., len(x))[:, None]
        np.testing.assert_allclose(candidate.gas_readout.logits(x), candidate.gas_readout.logits(x * gain),
                                   atol=1e-11, rtol=0)

    def test_incomplete_class_projection_keeps_the_last_readout(self):
        candidate, _ = fit_gas_head(copy.deepcopy(self.parent), self.train.x, self.train.y)
        original = copy.deepcopy(candidate.meta[HEAD_KEY])
        mask = self.train.y != 0
        updated, audit = fit_gas_head(candidate, self.train.x[mask], self.train.y[mask])
        self.assertEqual(audit["fit"], "insufficient_class_support")
        self.assertEqual(updated.meta[HEAD_KEY], original)

    def test_non_a_predictors_are_unchanged(self):
        for task in ("B", "C"):
            with self.subTest(task=task):
                original = Model.load(self.data / task / "checkpoint.npz")
                sample = original.mean[None, :]
                probability = original.predict(sample).copy()
                updated = enable_gas_head(original)
                self.assertIs(updated, original)
                np.testing.assert_array_equal(updated.predict(sample), probability)

    def test_class_collapse_is_rejected_even_with_macro_f1_gain(self):
        before = {"macro_f1": .7, "accuracy": .85}
        after = {"macro_f1": .8, "accuracy": .90}
        old = {"Acetaldehyde": {"support": 109, "recall": .20}}
        new = {"Acetaldehyde": {"support": 109, "recall": .0}}
        self.assertFalse(gas_promotion(before, after, old, new)[0])


if __name__ == "__main__":
    unittest.main()
