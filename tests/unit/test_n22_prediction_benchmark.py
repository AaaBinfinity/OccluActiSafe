import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.benchmark_n22_prediction import expected_prediction, sha256, timed


class BenchmarkTests(unittest.TestCase):
    def test_discards_warmup_and_counts_only_timed_calls(self):
        calls = []

        def stable():
            calls.append(1)
            return (np.ones(2),)

        values, result = timed(stable, False, samples=5, warmup=2)
        self.assertEqual((len(calls), len(values)), (7, 5))
        self.assertTrue(all(t >= 0 for t in values))
        np.testing.assert_array_equal(result[0], np.ones(2))

    def test_rejects_drift_between_calls(self):
        counts = iter(range(3))
        with self.assertRaisesRegex(ValueError, "不一致"):
            timed(lambda: (np.array([next(counts)]),), False, samples=2, warmup=1)

    def test_replays_archived_mode_confidence_in_original_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation_predictions.npz"
            np.savez(path, predictions=np.zeros((1, 2, 50, 2)), logits=[[1000., 1000.+np.log(3)]])
            _, probs = expected_prediction("gru", path.parent, {path.name: sha256(path)}, {})
            np.testing.assert_allclose(probs, [.25, .75], atol=1e-12)
