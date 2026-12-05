import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from occluactisafe.evaluation.carla_projection import (
    _fit_roadside, _group_summary, _project_box, write_geometry_evidence,
)


class CapturedCarlaProjectionTests(unittest.TestCase):
    def test_l01_l04_recompute_all_four_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            passed = write_geometry_evidence(folder)
            self.assertEqual(len(passed), 4)
            self.assertTrue(all(passed.values()))
            self.assertEqual(set(passed), {p.stem for p in folder.glob("*.json")})
            ray = json.loads((folder / "ray_cases.json").read_text(encoding="utf-8"))
            self.assertEqual(ray["rays"][2]["reason"], "ground_behind_camera")
            self.assertIsNone(ray["rays"][2]["point_m"])
            report = json.loads((folder / "calibration_report.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(report["validation_errors_m"][0], .5)

    def test_calibration_uses_static_map_only_and_excludes_vehicle_scene_snapshot(self):
        pose = np.eye(4)
        pose[2, 3] = 4.
        sensor = dict(K=[[100., 0., 100.], [0., 100., 50.], [0., 0., 1.]],
                      camera_to_carla_world=pose.tolist(), width=200, height=100)
        scene = dict(camera_calibration={"路侧": sensor, "车端": sensor},
                     roadside_camera_fixed_world_pose={"attached_to_vehicle": False})
        points = np.array([(x, y, 0.) for x in range(9, 36) for y in range(-8, 9)])
        fit, support, record = _fit_roadside(scene, points)
        self.assertLess(record["validation_p95_m"], 1e-8)
        self.assertFalse(set(record["training_indices"]).intersection(record["heldout_indices"]))
        box = [90., 50., 110., 70.]
        good = _project_box(box, "roadside", scene["camera_calibration"], fit, support)
        np.testing.assert_allclose(good.xy_m, [20., 0.], atol=1e-8)
        missing = _project_box(box, "vehicle", scene["camera_calibration"], fit, support)
        self.assertEqual(missing.reason, "missing_frame_capture_pose")
        self.assertIsNone(missing.xy_m)
        scene["roadside_camera_fixed_world_pose"]["attached_to_vehicle"] = True
        with self.assertRaisesRegex(ValueError, "roadside_pose_not_static"):
            _fit_roadside(scene, points)

    def test_undefined_absolute_error_is_preserved_with_valid_proxy_and_miss(self):
        result = _group_summary([dict(raw_index=1, proxy_error_m=.25), dict(raw_index=None, proxy_error_m=None)])
        self.assertEqual((result["references"], result["matched"], result["valid_proxy_pairs"]), (2, 1, 1))
        self.assertEqual(result["p95_proxy_error_m"], .25)
        self.assertEqual(result["actor_xy_pairs"], 0)
        self.assertIsNone(result["actor_xy_p95_m"])
        self.assertIsNone(_group_summary([])["p95_proxy_error_m"])


if __name__ == "__main__":
    unittest.main()
