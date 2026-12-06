import unittest
from pathlib import Path

import numpy as np

from scripts.audit_n22_carla_windows import contained, coverage, inspect_scene


class ExistingCarlaWindowsTests(unittest.TestCase):
    def test_short_native_group_and_unrelated_groups_cannot_cover_four_seconds(self):
        for source_time in (4.3, 500.8):
            taps = coverage(source_time + np.arange(30) * .05)
            self.assertEqual(len(taps), 15)
            self.assertFalse(any(row["future"] or row["history"] for row in taps))

    def test_exactly_60_real_10hz_points_provide_one_joint_anchor(self):
        stamps = 209.32 + np.arange(119) * .05
        taps = coverage(stamps)
        self.assertEqual([r["tenth"] for r in taps if r["future"] and r["history"]], [19])
        missing = coverage(np.delete(stamps, 80))
        self.assertFalse(any(r["future"] and r["history"] for r in missing))

    def test_invalid_clocks_and_paths_are_rejected(self):
        for times in ([], [0, 0], [1, 0], [0, np.nan]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                coverage(times)
        with self.assertRaises(ValueError):
            contained(Path.cwd(), "../another-role")

    def test_unapproved_roles_cannot_access_any_group_files(self):
        for role in ("test", "risk_val", "anything"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "仅允许"):
                inspect_scene(Path("nonexistent"), Path("nonexistent"), {"project_role":role})
