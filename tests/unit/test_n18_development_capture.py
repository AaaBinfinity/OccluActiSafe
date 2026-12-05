from types import SimpleNamespace
import unittest

from occluactisafe.simulation.n18_capture import FRAMES, MAP, SCENES, optical_metadata


class DevelopmentCapture(unittest.TestCase):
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
