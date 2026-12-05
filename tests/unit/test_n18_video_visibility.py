"""相机采集视锥与未知区的独立格心点算例。"""
import unittest

import numpy as np

from occluactisafe.perception.video_visibility import visibility_audit


class VideoVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[20.,0.,20.],[0.,20.,20.],[0.,0.,1.]])
        self.pose = np.diag([1.,-1.,-1.,1.])
        self.pose[2,3] = 10.
        self.plane = (0.,0.,1.,0.)

    def audit(self, **options):
        args = dict(k=self.k, camera_to_world=self.pose, width=40, height=40, plane=self.plane,
                    half_extent_m=20., resolution_m=2.)
        return visibility_audit(**(args | options))

    def test_nadir_ground_footprint_and_uncertified_free_space(self):
        result = self.audit()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["inside_image_ground_cells"], 100)
        self.assertEqual(result["outside_image_ground_cells"], 300)
        self.assertEqual(result["inside_image_row_runs"], [[r,5,15] for r in range(5,15)])
        self.assertAlmostEqual(result["horizontal_fov_deg"], 90.)
        self.assertEqual(result["certified_free_cells"], 0)
        self.assertEqual(result["unknown_occupancy_cells"], 400)
        self.assertIsNone(result["measured_occluded_cells"])

    def test_ground_behind_camera_and_translated_camera(self):
        self.pose[:3,:3] = np.eye(3)
        self.pose[:2,3] = [14.,-7.]
        result = self.audit()
        self.assertEqual(result["inside_image_ground_cells"], 0)
        self.assertEqual(result["grid_bounds_xy_m"], [-6.,-27.,34.,13.])
        self.assertEqual(result["unknown_occupancy_cells"], 400)

    def test_missing_plane_and_capture_pose_are_reported_without_false_visibility(self):
        for options, reason in [({"plane":None},"ground_plane_unavailable"),
                                ({"camera_to_world":None},"invalid_capture_pose"),
                                ({"k":None},"invalid_intrinsics_or_image")]:
            report = self.audit(**options)
            self.assertEqual(report["reason"], reason)
            self.assertIsNone(report["inside_image_ground_cells"])
            self.assertEqual(report["unknown_occupancy_cells"],400)

    def test_b02_frustum_accepts_only_camera_ground_and_sampling_parameters(self):
        with self.assertRaises(TypeError):
            self.audit(hidden_pedestrian_future=[10.,30.])
        self.assertEqual(self.audit()["evaluated_occluders"], 0)

    def test_published_affine_uses_its_inverse_and_records_provenance(self):
        self.pose[0,0] = 2.
        self.assertEqual(self.audit()["reason"], "invalid_capture_rotation")
        result = self.audit(published_affine=True)
        self.assertEqual(result["extrinsics_model"], "published_affine")
        self.assertEqual(result["inside_image_ground_cells"], 200)
