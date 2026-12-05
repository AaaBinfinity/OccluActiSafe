import unittest

from occluactisafe.evaluation.carla_capture_scoring import _score_one, _stats


class CaptureScoringTests(unittest.TestCase):
    def setUp(self):
        self.pred = dict(frame=4,side="路侧",scene="fixture",capture_s=1.1,camera_xy_m=[0.,0.],
                         tracks=[dict(track_id="x1",reason=None,valid=True,xy_m=[10.6,.8],xyxy=[1,2,4,5],category="vehicle")])
        corners = [[9.,-1.,0.],[11.,-1.,0.],[11.,1.,0.],[9.,1.,0.]]
        self.truth = dict(frame=4,side="路侧",capture_s=1.1,labels=[dict(actor_id=2,category="vehicle",
                          bbox_xyxy_visible_pixels=[1,2,4,5])],
                          footprints={"2":dict(corners_project_xyz_m=corners,center_project_xyz_m=[10.,0.,0.])})

    def test_independent_center_keeps_units_and_matches_at_iou50(self):
        rows, unmatched = _score_one(self.pred,self.truth)
        self.assertEqual(unmatched,0)
        self.assertAlmostEqual(rows[0]["actor_center_error_m"],1.)
        self.assertEqual(rows[0]["range_bin"],"0_20m")
        self.assertAlmostEqual(_stats(rows)["rmse_m"],1.)

    def test_unconfirmed_track_never_counts_as_true_location(self):
        self.pred["tracks"][0].update(reason="not_current_confirmed_measurement",valid=False,xy_m=None)
        rows, unmatched = _score_one(self.pred,self.truth)
        self.assertEqual((len(rows),unmatched),(1,0))
        self.assertIsNone(rows[0]["actor_center_error_m"])
        self.assertEqual(_stats(rows)["valid_pairs"],0)

    def test_checks_capture_frame_and_footprint_reference(self):
        self.truth["frame"] = 5
        with self.assertRaises(ValueError):
            _score_one(self.pred,self.truth)
        self.truth["frame"] = 4
        self.truth["footprints"]["2"]["center_project_xyz_m"] = [30.,0.,0.]
        with self.assertRaises(ValueError):
            _score_one(self.pred,self.truth)
