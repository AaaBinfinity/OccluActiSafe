from types import SimpleNamespace
import unittest

import numpy as np

from occluactisafe.simulation.n18_capture import (
    FRAMES, MAP, SCENES, INDEPENDENT_SCENES, independent_route, optical_metadata, verify_view_motion,
)


class DevelopmentCapture(unittest.TestCase):
    def test_independent_layout_requires_separation_from_every_preceding_route(self):
        old = dict(road_id=1,start_carla_xy_m=[0.,0.],carla_heading_deg=180.)
        first = dict(road_id=2,start_carla_xy_m=[100.,0.],carla_heading_deg=270.)
        nxt = dict(road_id=3,start_carla_xy_m=[50.,100.],carla_heading_deg=90.)
        self.assertTrue(independent_route(nxt,[old,first]))
        for bad in [nxt|{"road_id":1}, nxt|{"carla_heading_deg":-95.}, nxt|{"start_carla_xy_m":[97.,1.]}]:
            self.assertFalse(independent_route(bad,[old,first]))
        self.assertEqual({s[1] for s in INDEPENDENT_SCENES},{16.,32.})
        self.assertEqual(len({s[3] for s in INDEPENDENT_SCENES}),2)
        self.assertNotIn("vehicle.audi.a2",{s[3] for s in INDEPENDENT_SCENES})
    def test_frozen_map_and_both_distance_bands_for_both_types(self):
        self.assertEqual(MAP, "Town05_Opt")
        self.assertGreater(FRAMES, 2)
        for distances in zip(*(s[1:] for s in SCENES)):
            self.assertTrue(any(0 <= d < 20 for d in distances))
            self.assertTrue(any(20 <= d < 40 for d in distances))

    def test_pose_belongs_to_exposure_and_snapshot(self):
        image = SimpleNamespace(frame=90,timestamp=1.25,width=1920,height=1080,
                                transform=SimpleNamespace(get_matrix=lambda:[[1]]))
        snapshot = SimpleNamespace(frame=90,timestamp=SimpleNamespace(elapsed_seconds=1.25))
        meta = optical_metadata(image,snapshot)
        self.assertEqual(meta["camera_to_carla_world"], [[1]])
        snapshot.frame -= 1
        with self.assertRaises(ValueError):
            optical_metadata(image,snapshot)
        snapshot.frame += 1
        snapshot.timestamp.elapsed_seconds += .05
        with self.assertRaises(ValueError):
            optical_metadata(image,snapshot)

    def test_stalled_mobile_view_fails_while_fixed_camera_holds(self):
        frames = [{"side":side,"camera_to_carla_world":np.eye(4)} for i in range(FRAMES) for side in ("车端","路侧")]
        with self.assertRaisesRegex(ValueError,"车端实际曝光位姿"):
            verify_view_motion(frames)
        for i,row in enumerate(frames[::2]):
            row["camera_to_carla_world"][0,3] = i*.35
        result = verify_view_motion(frames)
        self.assertAlmostEqual(result["车端"]["end_to_end_m"], 2.45)
        self.assertEqual(result["路侧"]["end_to_end_m"], 0.)
