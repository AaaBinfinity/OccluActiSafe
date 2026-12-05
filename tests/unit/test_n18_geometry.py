import unittest

import numpy as np

from occluactisafe.perception.calibration import carla_camera_to_project, fit_homography
from occluactisafe.perception.projection import (
    bottom_contact, project_fixed, project_mobile, ray_ground_intersection,
)


class FixedCameraGeometryTests(unittest.TestCase):
    def setUp(self):
        self.pixels = np.array([(0, 0), (100, 0), (100, 100), (0, 100), (50, 10),
                                (30, 50), (65, 80), (10, 30)], dtype=float)
        self.world = self.pixels * 0.1
        self.validation = np.array([(50, 25), (70, 65)], dtype=float)

    def fit(self, pixels=None, ground=None, **options):
        return fit_homography(self.pixels if pixels is None else pixels,
                              self.world if ground is None else ground,
                              validation_image_xy=self.validation,
                              validation_ground_xy=self.validation * 0.1, **options)

    def test_l01_known_homography_units_and_covariance(self):
        for multiplier in (1., -12., 1e-6):
            result = project_fixed((50, 25), np.diag([.1, .1, 1.]) * multiplier,
                                   pixel_sigma_px=2., ground_sigma_m=0.)
            self.assertTrue(result.valid)
            np.testing.assert_allclose(result.xy_m, [5., 2.5], atol=1e-8, rtol=0.)
            np.testing.assert_allclose(result.covariance_m2, np.eye(2)*.04)

    def test_l02_four_controls_consensus_and_independent_residuals(self):
        world = self.world + [2345678., -3456789.]
        heldout_world = self.validation * .1 + [2345678., -3456789.]
        offset = np.array([[.3, .4], [.0, .0]])
        fit = fit_homography(self.pixels[:4], world[:4], validation_image_xy=self.validation,
                             validation_ground_xy=heldout_world + offset)
        np.testing.assert_array_equal(fit.inlier_mask, np.ones(4, dtype=bool))
        np.testing.assert_allclose(fit.validation_errors_m, [.5, 0.], atol=1e-8)
        measured = project_fixed(self.validation[0], fit, ground_sigma_m=0.)
        np.testing.assert_allclose(measured.xy_m, heldout_world[0], atol=1e-8, rtol=0.)
        np.testing.assert_allclose(measured.covariance_m2, .01*np.eye(2) + offset.T@offset/2,
                                   atol=1e-8)

    def test_l02_rejects_collinear_and_insufficient_consensus(self):
        line = np.array([(i, 2*i) for i in range(len(self.world))])
        for src, dst in ((line, self.world), (self.pixels, line)):
            with self.assertRaisesRegex(ValueError, "collinear"):
                self.fit(src, dst)
        contaminated = self.world.copy()
        contaminated[-1] += [7., -5.]
        fit = self.fit(ground=contaminated)
        np.testing.assert_array_equal(fit.inlier_mask, [True]*7 + [False])
        with self.assertRaisesRegex(ValueError, "insufficient_ransac_inliers"):
            self.fit(ground=contaminated, min_inliers=8)

    def test_rejects_validation_leak_and_projection_outside_control_hull(self):
        with self.assertRaisesRegex(ValueError, "validation_control_overlap"):
            fit_homography(self.pixels, self.world, validation_image_xy=self.pixels[:1],
                           validation_ground_xy=self.world[:1])
        result = project_fixed((101, 25), self.fit())
        self.assertEqual(result.reason, "outside_calibrated_region")
        self.assertIsNone(result.xy_m)
        self.assertIsNone(result.covariance_m2)

    def test_invalid_horizon_or_covariance_has_no_position(self):
        matrix = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., -50.]])
        cases = [(project_fixed((50, 25), matrix), "homography_horizon"),
                 (project_fixed((1, 1), np.zeros((3, 3))), "singular_homography"),
                 (project_fixed((1, 1), np.eye(3), pixel_sigma_px=0.), "invalid_projection_uncertainty")]
        for result, reason in cases:
            self.assertFalse(result.valid)
            self.assertEqual(result.reason, reason)
            self.assertIsNone(result.xy_m)

    def test_box_contact_rejects_cut_off_feet(self):
        self.assertEqual(bottom_contact((12, 0, 18, 17), 100, 50), (15., 17.))
        for box in ((12, 0, 18, 49), (0, 2, 10, 7), (4, 2, 100, 7)):
            with self.assertRaisesRegex(ValueError, "truncated_contact"):
                bottom_contact(box, 100, 50)
        with self.assertRaisesRegex(ValueError, "invalid_box"):
            bottom_contact((12, 4, 11, 10), 100, 50)


class MobileCameraGeometryTests(unittest.TestCase):
    def setUp(self):
        self.camera = np.array([[20., 0., 10.], [0., 20., 5.], [0., 0., 1.]])
        self.pose = np.diag([1., -1., -1., 1.])
        self.pose[2, 3] = 10.
        self.plane = (0., 0., 1., 0.)

    def project(self, pixel=(10, 5), **changes):
        params = dict(pixel_xy=pixel, intrinsics=self.camera, camera_to_world=self.pose,
                      ground_plane=self.plane, capture_time_s=1.2, pose_time_s=1.2,
                      ground_sigma_m=.4, pixel_sigma_px=2.)
        params.update(changes)
        return project_mobile(**params)

    def test_l03_down_parallel_up_and_ground_at_camera(self):
        self.assertEqual(ray_ground_intersection((0, 0, 10), (0, 0, -1)), (0., 0., 0.))
        for direction, reason in [((1, 0, 0), "parallel"), ((0, 0, 1), "behind")]:
            with self.assertRaisesRegex(ValueError, reason):
                ray_ground_intersection((0, 0, 10), direction)
        with self.assertRaisesRegex(ValueError, "behind"):
            ray_ground_intersection((0, 0, 0), (0, 0, -1))
        self.assertEqual(self.project().xy_m, (0., 0.))
        np.testing.assert_allclose(self.project().covariance_m2, np.eye(2)*1.16)

    def test_l04_only_capture_pose_is_accepted(self):
        poses = {1.2: self.pose.copy(), 1.5: self.pose.copy()}
        def captured_frame():
            return self.project(camera_to_world=poses[1.2], pose_time_s=1.2)
        at_capture = captured_frame()
        poses[1.5][:3, 3] += 20.
        self.assertEqual(at_capture, captured_frame())
        delayed = self.project(camera_to_world=poses[1.5], pose_time_s=1.5)
        self.assertFalse(delayed.valid)
        self.assertEqual(delayed.reason, "capture_pose_time_mismatch")
        self.assertIsNone(delayed.xy_m)
        moved_frame = self.project(camera_to_world=poses[1.5], pose_time_s=1.5, capture_time_s=1.5)
        self.assertEqual(moved_frame.xy_m, (20., 20.))

    def test_sloped_plane_uncertainty_matches_pixel_finite_differences(self):
        plane = (.15, -.1, 1., -.2)
        pixel = np.array([12., 7.])
        def project_uv(uv):
            return self.project(uv, ground_plane=plane, pixel_sigma_px=1., ground_sigma_m=0.)
        jacobian = np.empty((2, 2))
        for i, step in enumerate(np.eye(2)*.001):
            plus, minus = project_uv(pixel + step), project_uv(pixel - step)
            jacobian[:, i] = (np.array(plus.xy_m) - minus.xy_m)/.002
        np.testing.assert_allclose(project_uv(pixel).covariance_m2, jacobian @ jacobian.T,
                                   rtol=1e-8)

    def test_missing_plane_bad_pose_or_intrinsics_never_emit_observation(self):
        bad_pose = self.pose.copy()
        bad_pose[1, 1] = 1.  # 反射矩阵意味着手性没有转换到统一坐标。
        for result in (self.project(ground_plane=None), self.project(intrinsics=np.zeros((3, 3))),
                       self.project(camera_to_world=bad_pose), self.project(pixel=(np.nan, 1.))):
            self.assertFalse(result.valid)
            self.assertIsNone(result.xy_m)
            self.assertIsNone(result.covariance_m2)

    def test_carla_optical_axes_map_axes_and_translation(self):
        ue = np.eye(4)
        ue[:3, 3] = [10., 20., 3.]
        optical = carla_camera_to_project(ue)
        np.testing.assert_array_equal(optical @ [0., 0., 1., 1.], [11., -20., 3., 1.])
        np.testing.assert_array_equal(optical @ [1., 1., 0., 0.], [0., -1., -1., 0.])
        self.assertAlmostEqual(np.linalg.det(optical[:3, :3]), 1.)


if __name__ == "__main__":
    unittest.main()
