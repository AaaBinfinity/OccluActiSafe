import json
import tempfile
import unittest
from pathlib import Path

from occluactisafe.experiments.prediction_matrix import CASES, pending, publish, read_config
from occluactisafe.prediction.evaluate import sha256


class PredictionQueueTest(unittest.TestCase):
    def test_all_arms_have_fixed_seeds_and_exposure_limit(self):
        cfg = read_config()
        self.assertEqual(CASES, tuple((a, s) for a in cfg["arms"] for s in (17, 29, 43)))
        self.assertEqual((len(CASES) * 1239, len(CASES) * 3 * 26413), (22302, 1426302))
        self.assertEqual(cfg["action"], "check")

    def test_previously_verified_weight_cannot_change_before_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm, seed = CASES[0]
            directory = root / arm / f"seed_{seed}"
            directory.mkdir(parents=True)
            weight = directory / "best.pt"
            weight.write_bytes(b"original")
            item = dict(arm=arm, seed=seed, directory=str(directory), source_sha256={"best.pt": sha256(weight)})
            self.assertEqual(pending(root, [item]), CASES[1:])
            weight.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA"):
                pending(root, [item])
            with self.assertRaisesRegex(ValueError, "前缀"):
                pending(root, [dict(item, seed=29)])

    def test_invalid_status_does_not_truncate_saved_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "status.json"
            publish(dest, {"updates": 1239, "state": "first_verified"})
            with self.assertRaises(ValueError):
                publish(dest, {"value": float("nan")})
            self.assertEqual(json.loads(dest.read_bytes())["updates"], 1239)
