import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import archive_n21_selection_diagnostics as audit


class SelectionDiagnosticsTests(unittest.TestCase):
    def test_fixed_scene_directions_cancel_after_opposite_velocity_rotation(self):
        ends=np.array([[[5.,2.],[-5.,2.],[0.,-4.]],[[105.,9.],[95.,9.],[100.,3.]],[[1.,4.],[2.,4.],[3.,4.]]])
        v=np.array([[2.,0.],[-2.,0.],[0.,0.]])
        stats,raw=audit.mode_directions(ends,v,np.array([True,True,False]))
        self.assertEqual((stats["moving"],stats["positive"],stats["negative"]),(2,1,1))
        np.testing.assert_allclose(stats["scene_resultant"],[1.,1.,1.])
        np.testing.assert_allclose(stats["target_resultant"],[0.,0.,0.])
        np.testing.assert_allclose(stats["opposite_angle_deg"],[0.,0.,0.])
        np.testing.assert_equal(raw["index"],[0,1])

    def test_line_segment_clamps_ends_and_skips_padded_closer_geometry(self):
        start=np.zeros((3,2,2))
        delta=np.broadcast_to([[[3.,0.],[0.,2.]]],(3,2,2))
        q=np.array([[-3.,4.],[10.,0.],[0.,0.]])
        keep=np.array([[True,False],[True,False],[False,False]])
        result=audit.nearest_segment(q,start,delta,keep)
        np.testing.assert_equal(result,[5.,7.,np.inf])
        angles=audit.signed_angle(np.array([[1.,0.],[1.,0.]]),np.array([[0.,1.],[0.,-1.]]))
        np.testing.assert_allclose(angles,[90.,-90.])

    def test_extra_file_and_changed_bytes_are_rejected_before_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)
            run=source/audit.CV_RUN
            run.mkdir()
            report=run/audit.CV_REPORT
            report.write_text('{"status":"verified"}',encoding="utf-8")
            known={report.relative_to(source).as_posix():audit.sha256(report)}
            with patch.object(audit,"CV_HASHES",known):
                self.assertEqual(audit.cv_originals(source)["status"],"verified")
                extra=run/"other"
                extra.write_bytes(b"untouched")
                with self.assertRaisesRegex(ValueError,"集合"):
                    audit.cv_originals(source)
                self.assertEqual(extra.read_bytes(),b"untouched")
                extra.unlink()
                report.write_text("{}",encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"SHA"):
                    audit.cv_originals(source)
