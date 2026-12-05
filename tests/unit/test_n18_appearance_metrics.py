import unittest

from occluactisafe.evaluation.spd_appearance_study import band_summary


class AppearanceMetricsTests(unittest.TestCase):
    def test_same_population_and_missing_reference(self):
        rows=[dict(gt_xy_m=[0,0],track_id="t",baseline_error_m=2.,appearance_error_m=1.),
              dict(gt_xy_m=[2,0],track_id="u",baseline_error_m=None,appearance_error_m=4.),
              dict(gt_xy_m=None,track_id="v",baseline_error_m=None,appearance_error_m=None),
              dict(gt_xy_m=[1,2],track_id=None,baseline_error_m=None,appearance_error_m=None)]
        report=band_summary(rows)
        self.assertEqual((report["references"],report["measurable_reference"],report["matched"]),(4,3,3))
        self.assertEqual((report["common_valid"],report["new_valid"],report["lost_valid"]),(1,1,0))
        self.assertEqual(report["common_appearance_p95_m"],1.)
        self.assertEqual(report["baseline_p95_m"],2.)
        self.assertAlmostEqual(report["appearance_p95_m"],3.85)
        self.assertIsNone(band_summary([])["appearance_p95_m"])
