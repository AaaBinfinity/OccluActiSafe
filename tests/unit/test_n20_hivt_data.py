import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from occluactisafe.prediction.hivt_data import (ACTORS, CityLanes, HiVTData, INPUT_LAYOUT,
    STEPS, digest_json, local_to_world, scene_inputs, world_to_local)


class HiVTSceneTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.array([400_000., 4_700_000., np.pi / 2])
        self.ids = ["target", "A", "B", "expired", "far"]
        self.xy = np.zeros((5, STEPS, 2))
        self.xy[1, :, 0] = 2
        self.xy[2, :, 0] = -2
        self.xy[4, :, 1] = 51
        self.mask = np.ones(self.xy.shape[:2], dtype=bool)
        self.mask[3, -1] = False
        self.xy[3, -1] = np.nan
        self.mask[1, 12] = False
        self.xy[1, 12] = 4e9
        self.lanes = CityLanes(local_to_world([[1, 0], [-1, 0], [100, 0]], self.pose),
                               [[0, 1], [0, -1], [0, 1]], [[1, 3, 1], [0, 2, 0], [0, 0, 0]], [], {}, {})

    def test_meter_roundtrip_rotated_lane_direction_and_attributes(self):
        points = np.array([[40.2, -71.4], [0, 0]])
        np.testing.assert_allclose(world_to_local(local_to_world(points, self.pose), self.pose),
                                   points, atol=1e-8)
        x, _, ids, _ = scene_inputs(self.xy, self.mask, self.ids, "target", self.pose, self.lanes)
        pos = ids.tolist().index(0)
        np.testing.assert_allclose(x["lane_positions"][pos], [1, 0], atol=1e-8)
        np.testing.assert_allclose(x["lane_vectors"][pos], [1, 0], atol=1e-8)
        self.assertEqual(x["turn_directions"][pos], 3)
        self.assertEqual(x["traffic_controls"][pos], 1)
        self.assertFalse(x["lane_mask"][2:].any())

    def test_current_neighbor_missing_history_and_spatial_mask(self):
        x, chosen, ids, count = scene_inputs(self.xy, self.mask, self.ids, "target", self.pose, self.lanes)
        self.assertEqual(chosen.tolist(), [0, 1, 2])
        self.assertEqual(count, 2)
        self.assertNotIn(2, ids)
        self.assertFalse(x["observed"][1, 12])
        np.testing.assert_array_equal(x["positions"][1, 12], [0, 0])
        self.assertFalse(x["observed"][3:].any())
        np.testing.assert_array_equal(x["positions"][0, -1], [0, 0])

    def test_cap_keeps_target_and_breaks_distance_tie_by_track_identity(self):
        ids = ["t", *reversed([f"a{i:02}" for i in range(11)])]
        xy = np.zeros((len(ids), STEPS, 2))
        x, chosen, _, n = scene_inputs(xy, np.ones(xy.shape[:2], bool), ids, "t", self.pose, self.lanes)
        self.assertEqual([ids[i] for i in chosen], ["t", *[f"a{i:02}" for i in range(8)]])
        self.assertEqual(n, 11)
        self.assertEqual(int(x["observed"].sum()), ACTORS * STEPS)

    def test_missing_anchor_or_nonfinite_measured_point_rejected(self):
        with self.assertRaises(ValueError):
            scene_inputs(self.xy, self.mask, self.ids, "expired", self.pose, self.lanes)
        self.xy[0, 0] = np.inf
        with self.assertRaises(ValueError):
            scene_inputs(self.xy, self.mask, self.ids, "target", self.pose, self.lanes)

    def test_inputs_do_not_read_labels_and_future_replacement_is_inert(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "train"
            case.mkdir()
            (root / "manifest.json").write_text(json.dumps({"status": "completed", "identity": {},
                                                           "data_sha256": digest_json({})}))
            (case / "keys.json").write_text('[{"track_id":"t"}]')
            for name, (dtype, shape) in INPUT_LAYOUT.items():
                np.save(case / (name + ".npy"), np.zeros((1, *shape), dtype=dtype))
            bank = HiVTData(root, "train")
            before = bank.inputs([0])
            with self.assertRaises(FileNotFoundError):
                bank.labels([0])
            for key, arr in (("truth", np.full((1, 50, 2), 999.)),
                             ("future_mask", np.ones((1, 50), bool))):
                np.save(case / (key + ".npy"), arr)
            self.assertTrue((bank.labels([0])[0] == 999).all())
            for key, arr in HiVTData(root, "train").inputs([0]).items():
                np.testing.assert_array_equal(arr, before[key])
            with self.assertRaises(ValueError):
                HiVTData(root, "test")
            del bank  # Windows 必须先释放映射，才能清理此测试的临时缓存。

    def test_map_merge_keeps_latest_source_and_drops_only_zero_vectors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lane = {"centerline": ["(1,2)", "(1,2)", "(4,6)"], "turn_direction": "NONE",
                    "is_intersection": False, "has_traffic_control": False}
            (root / "yizhuang_hdmap1.json").write_text(json.dumps({"LANE": {"x": lane}}))
            lane["turn_direction"] = "UTURN"
            (root / "yizhuang_hdmap2.json").write_text(json.dumps({"LANE": {"x": lane}}))
            city = CityLanes.read(root)
            self.assertEqual(city.stats["duplicate_id_occurrences"], 1)
            self.assertEqual(city.stats["zero_length_segments"], 1)
            self.assertEqual(city.lineage[0]["raw_segment_indices"], [1])
            self.assertEqual(city.lineage[0]["map"], "yizhuang_hdmap2.json")
            self.assertEqual(city.attributes[0].tolist(), [0, 3, 0])
