from copy import deepcopy
import unittest

import numpy as np

from occluactisafe.perception.vehicle_occlusion import possible_vehicle_occlusion, run_mask


class ObservedVehicleTests(unittest.TestCase):
    def setUp(self):
        # 光轴沿地图 +X，相机 y 像素向下。中心射线高于地面 2m。
        self.pose = np.array([[0.,0.,1.,0.], [-1.,0.,0.,0.], [0.,-1.,0.,2.], [0.,0.,0.,1.]])
        self.frame = dict(side="vehicle-side", sequence="0001", frame="000003", site="s",
                          capture_us=3000000, replay_source_available_s=3.1, pose_source_times=[["past", 2999999]],
                          camera_K=[[30.,0.,25.], [0.,30.,25.], [0.,0.,1.]])
        self.car = dict(sensor_id="vehicle-side", episode_id="s-0001", frame_id="vehicle-side:0001:000003",
                        capture_s=3., source_available_s=3.05, xyxy=[18.,25.,32.,35.], xy_m=[6.,0.],
                        contact_uv=[25.,35.], category="vehicle", valid=True, track_id="T")

    def evaluate(self, tracks):
        return possible_vehicle_occlusion(self.frame, tracks, self.pose, [0.,0.,1.,0.],
                                          (50,50), half_extent_m=12., resolution_m=1.)

    def test_pixels_and_foreground_range_independently_match_each_cell(self):
        result = self.evaluate([self.car])
        mask = run_mask(result["possible_occluded_row_runs"], (24,24))
        correct = np.zeros_like(mask)
        for row in range(24):
            for col in range(24):
                x, y = col-11.5, row-11.5
                if x <= 0 or np.hypot(x,y) <= 6.:
                    continue
                u, v = 25-30*y/x, 25+60/x
                correct[row,col] = 18 <= u <= 32 and 25 <= v <= 35
        np.testing.assert_array_equal(mask, correct)
        self.assertGreater(int(mask.sum()), 0)
        self.assertEqual(result["possible_occluded_cells"], int(mask.sum()))
        self.assertEqual(result["unknown_occupancy_cells"], 576)
        self.assertEqual(result["certified_free_cells"], 0)

    def test_double_coverage_unioned_and_invalid_vehicle_never_marks(self):
        one = self.evaluate([self.car])
        two = self.evaluate([self.car, dict(self.car, track_id="second")])
        self.assertEqual(one["possible_occluded_cells"], two["possible_occluded_cells"])
        result = self.evaluate([dict(self.car, valid=False),dict(self.car, category="vulnerable_road_user")])
        self.assertEqual(result["possible_occluded_cells"], 0)
        self.assertEqual(result["unknown_occupancy_cells"], 576)

    def test_hidden_truth_and_unavailable_observations_cannot_draw_occluders(self):
        initial = self.evaluate([self.car])
        mutable = deepcopy(self.car)
        mutable.update(hidden_actor_xy=[9.,0.], next_xy=[200.,4.], future_boxes=[[0.,0.,50.,50.]])
        self.assertEqual(initial, self.evaluate([mutable]))
        report = self.evaluate([dict(self.car, capture_s=3.5), dict(self.car, source_available_s=3.2),
                                dict(self.car, frame_id="vehicle-side:0001:000002"),
                                dict(self.car, sensor_id="infrastructure-side")])
        self.assertEqual(report["evaluated_occluders"], 0)
        self.assertEqual(report["certified_free_cells"], 0)
        self.frame["pose_source_times"] = [["future", 3000001]]
        with self.assertRaisesRegex(ValueError, "未来"):
            self.evaluate([self.car])

    def test_absent_calibration_keeps_unknown_and_does_not_report_zero_measured_occlusion(self):
        self.pose = None
        grid = self.evaluate([self.car])
        self.assertEqual(grid["status"], "invalid")
        self.assertIsNone(grid["possible_occluded_cells"])
        self.assertIsNone(grid["measured_occluded_cells"])
        self.assertEqual(grid["unknown_occupancy_cells"], 576)
