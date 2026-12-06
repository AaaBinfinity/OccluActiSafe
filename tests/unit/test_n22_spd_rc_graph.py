"""SPD 到 RC 的时间、方向、来源和缺测约束，构造夹具只验证机制。"""
import unittest

import numpy as np

from occluactisafe.prediction.hivt_data import CityLanes
from occluactisafe.prediction.rc_lane_relations import RoadRelations
from occluactisafe.prediction.spd_rc_graph import make_graph
from occluactisafe.prediction.spd_window import Point, input_digest


class SPDGraphTests(unittest.TestCase):
    def setUp(self):
        self.pose = [450000., 4300000., np.pi / 2]
        self.anchor = 7_000_000
        self.mean = np.arange(12, dtype=np.float32) + 1
        self.scale = np.arange(12, dtype=np.float32) + 2
        self.lanes = CityLanes([[450000.,4300015.]], [[0.,3.]], [[1,2,1]], [], {}, {})
        self.relations = RoadRelations([])

    def source(self, side="infrastructure-side"):
        ts = self.anchor + np.arange(-49,1)*100000
        ts[21] += 21000
        timeline = {}
        for j, t in enumerate(ts):
            t = int(t)
            frame = f"spd_{side}_0054_{j:06d}"
            # 世界北向为当前本车前向，物理速度为 2 m/s。
            xy = (450000.,4300020. + 2*(t-self.anchor)/1e6)
            timeline[t] = [Point(t,t+60000,xy,0,frame)]
        history = [dict(frame=p.frame, capture_us=p.capture_us, source_available_us=p.ready_us, xy_m=p.xy)
                   for (p,) in timeline.values()]
        row = dict(capture_us=self.anchor, cutoff_source_replay_us=self.anchor+60000, pose=self.pose,
                   pose_source={"pose_us":self.anchor-5000}, side=side, sequence="0054", arm="rgb",
                   source_track_id="self", history=history, key=history[-1]["frame"])
        return row, {"self":timeline}

    def graph(self, row, tracks, lanes=None):
        return make_graph(row,tracks,self.lanes if lanes is None else lanes,self.relations,self.mean,self.scale)

    def test_roadside_slot_coordinate_inverse_real_dt_and_training_normalization(self):
        for side, slot in (("infrastructure-side",1), ("vehicle-side",0)):
            with self.subTest(side=side):
                row, tracks = self.source(side)
                inputs, audit = self.graph(row,tracks)
                self.assertEqual(audit["source_slot"],slot)
                self.assertFalse(inputs["observed_mask"][...,1-slot].any())
                self.assertTrue(inputs["observed_mask"][0,0,:,slot].all())
                np.testing.assert_allclose(inputs["target_origin"][0], [20,0], atol=1e-8)
                np.testing.assert_allclose(inputs["anchor_position"][0,0], [0,0], atol=1e-8)
                np.testing.assert_allclose(inputs["anchor_velocity"][0,0], [2,0], atol=1e-6)
                self.assertAlmostEqual(inputs["sample_dt"][0,0,21,slot], .121, places=6)
                self.assertAlmostEqual(inputs["sample_dt"][0,0,22,slot], .079, places=6)
                np.testing.assert_allclose(inputs["features"][0,0,-1,slot,:6],
                                           (np.array([0,0,2,0,0,0])-self.mean[:6])/self.scale[:6],atol=1e-6)
                lane = inputs["lane_vectors"][0,0]
                np.testing.assert_allclose(lane[:, :4], [[-5,0,3,0],[-2,0,3,0]], atol=1e-6)
                self.assertEqual(inputs["lane_mask"][0].sum(), 2)
                self.assertTrue(inputs["feature_mask"][0,0,:,slot,8].all())
                self.assertFalse(inputs["feature_mask"][...,9:12].any())
                self.assertFalse(inputs["anchor_heading_known"].any())
                self.assertFalse(inputs["size_mask"].any())
                self.assertFalse(inputs["same_lane_known"].any())

    def test_late_future_duplicate_other_camera_and_other_sequence_do_not_supply_neighbors(self):
        row, tracks = self.source()
        base,_ = self.graph(row,tracks)
        t = self.anchor
        key = row["key"]
        additions = (
            Point(t+100000,t+100000,(450000.,4300021.),3,key[:-6]+"000050"),
            Point(t,t+60001,(450000.,4300021.),3,key),
            Point(t,t,(450000.,4300021.),3,key.replace("0054","0055")),
            Point(t,t,(450000.,4300021.),3,key.replace("infrastructure-side","vehicle-side")),
        )
        for i, point in enumerate(additions):
            tracks[str(i)] = {point.capture_us:[point]}
        tracks["duplicate"] = {t:[Point(t,t,(450001.,4300020.),0,key)]*2}
        changed, audit = self.graph({**row, "future":[1e9], "gt_track_id":"duplicate"}, tracks)
        self.assertEqual(input_digest(base), input_digest(changed))
        self.assertEqual(audit["chosen_track_ids"], ["self"])

    def test_visible_neighbors_selected_by_distance_and_id_with_partial_masks(self):
        row,tracks = self.source()
        t = self.anchor
        for name, dist in (("outside",50.01), ("boundary",50.), ("b",1.), ("a",1.)):
            p = Point(t,t,(450000.+dist,4300020.),3,row["key"])
            tracks[name] = {t:[p]}
        graph,audit = self.graph(row,tracks)
        self.assertEqual(audit["chosen_track_ids"],["self","a","b","boundary"])
        self.assertEqual(graph["categories"][0,1],3)
        self.assertEqual(graph["observed_mask"][0,1].sum(),1)
        self.assertFalse(graph["anchor_velocity_known"][0,1])
        self.assertFalse(graph["feature_mask"][0,1,:,:,2:8].any())
        self.assertEqual(graph["agent_mask"].sum(),4)
        polluted = {**row, "pixel_track_id":"outside", "gt_track_id":"outside",
                    "future_times_us":[t+1], "future":[[0.,0.]]}
        self.assertEqual(input_digest(graph),input_digest(self.graph(polluted,tracks)[0]))

    def test_unavailable_target_or_map_and_invalid_pose_reject(self):
        row,tracks = self.source()
        t = list(tracks["self"])[1]
        del tracks["self"][t]
        with self.assertRaises(ValueError):
            self.graph(row,tracks)
        row,tracks = self.source()
        with self.assertRaises(ValueError):
            self.graph({**row,"pose_source":{"pose_us":self.anchor+1}},tracks)
        with self.assertRaises(ValueError):
            self.graph({**row,"side":"ground_truth"},tracks)
        far = CityLanes([[100.,200.]],[[0.,1.]],[[0,0,0]],[],{},{})
        with self.assertRaises(ValueError):
            self.graph(row,tracks,far)
        with self.assertRaises(ValueError):
            make_graph(row,tracks,self.lanes,self.relations,self.mean,np.zeros(12))
