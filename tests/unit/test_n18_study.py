from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from occluactisafe.evaluation.video_projection_study import assess, run_mechanisms, verify


class ProjectionStudyTests(unittest.TestCase):
    def test_missing_references_and_failed_distance_are_preserved(self):
        limits = {"0_20m": .5, "20_40m": 1.}
        near = {"valid_count": 3, "p95_m": .5}
        far = {"valid_count": 0, "p95_m": None}
        spd = {"location": {"by_distance": {"0_20": near, "20_40": far}}}
        carla = {"bins": {"0_20m": {"valid_pairs": 3, "p95_m": .51},
                          "20_40m": {"valid_pairs": 3, "p95_m": 1.0}}}
        result = assess({"L01": True}, spd, carla, limits)
        self.assertEqual(result["distance_checks"], {
            "SPD_0_20m": True, "SPD_20_40m": False, "CARLA_0_20m": False, "CARLA_20_40m": True})
        self.assertFalse(result["video_control_eligible"])

    def test_exported_mechanism_and_input_identity(self):
        with TemporaryDirectory() as folder:
            self.assertTrue(all(run_mechanisms(Path(folder)).values()))
            self.assertEqual(len(list(Path(folder).glob("*.json"))), 6)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify(Path(folder) / "homography_cases.json", "0" * 64)
