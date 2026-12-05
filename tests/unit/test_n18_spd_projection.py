import unittest
from unittest.mock import Mock

import numpy as np

from occluactisafe.data.spd_projection import SPDGeometry, VEHICLE, transform
from occluactisafe.evaluation.projection_metrics import (
    WEIGHT_SHA, location_summary, pair_references, score_frame, score_published_frame, select_current_tracks,
)
from occluactisafe.perception.types import TrackNamespace
from occluactisafe.evaluation.spd_camera_convention import project_box_corners


def label(track="5", kind="Car"):
    return {"token":"camera-token", "track_id":track,"type":kind,"truncated_state":0,"occluded_state":2,
            "2d_box":{"xmin":20., "ymin":10., "xmax":80., "ymax":50.},
            "3d_dimensions":{"l":4., "w":2., "h":2.}, "3d_location":{"x":3., "y":4., "z":1.}}


class SPDProjectionTests(unittest.TestCase):
    def test_pixel_domain_convention_is_observable_off_axis(self):
        obj = label()
        obj.update(rotation=0., **{"3d_location":{"x":4.,"y":0.,"z":11.}})
        k = np.diag([100.,100.,1.])
        predicted = project_box_corners(obj,np.eye(4),k,None)
        np.testing.assert_allclose(predicted,[100./6,-10.,60.,10.])
        distorted = project_box_corners(obj,np.eye(4),k,np.array([-.3,.02,0.,0.,0.]))
        self.assertGreater(abs(predicted[2]-distorted[2]),1.)

    def test_affine_is_retained(self):
        matrix = transform({"transform":{"rotation":np.diag([1.,.84,1.]),"translation":[[2],[3],[4]]}})
        np.testing.assert_allclose(matrix @ [1.,2.,3.,1.], [3.,4.68,7.,1.])
        with self.assertRaises(ValueError):
            transform({"rotation":np.diag([-1.,1.,1.]),"translation":[0,0,0]})

    def test_mobile_pose_ignores_future_localization(self):
        g = object.__new__(SPDGeometry)
        g.rows = {(VEHICLE,"0001","7"):{"image_timestamp":"110000"}}
        g.pose_samples = {"0001":[(0,"1"),(100000,"2"),(200000,"3")]}
        def pose(side, seq, fid):
            self.assertNotEqual(fid, "3")
            result = np.eye(4)
            result[0,3] = 0 if fid=="1" else 1
            return None,None,result,None
        g.camera = Mock(side_effect=pose)
        p, inputs = g.capture_pose("0001","7")
        self.assertAlmostEqual(p[0,3],1.1)
        self.assertEqual(inputs,[("1",0),("2",100000)])
        g.rows[VEHICLE,"0001","7"]["image_timestamp"] = "-1"
        with self.assertRaisesRegex(ValueError,"no_past_pose"):
            g.capture_pose("0001","7")

    def test_fine_class_and_denominators_survive_vru_merge(self):
        candidate = {"xyxy":[20,10,80,50],"category":"vulnerable_road_user","track_id":"t",
                     "contact_uv":[50,50],"xy_m":[6.,8.],"valid":True,"reason":None}
        refs, extras, unsupported = score_frame([label(kind="Pedestrian"),label("6","Car"),
                                                label("8","TrafficCone")],[candidate],lidar_world=np.eye(4),
                                               camera_xy=np.zeros(2),width=100,height=100)
        self.assertEqual([r["error_m"] for r in refs],[5.,None])
        self.assertEqual(refs[0]["fine_class"],"pedestrian")
        self.assertEqual(refs[0]["sensor_distance_m"],5.)
        self.assertFalse(extras)
        self.assertEqual(unsupported,{"TrafficCone":1})
        result = location_summary([dict(side="vehicle-side",**x) for x in refs])
        self.assertEqual(result["all"]["reference_count"],2)
        self.assertEqual(result["all"]["valid_count"],1)
        self.assertEqual(result["by_distance"]["0_20"]["p95_m"],5.)
        self.assertFalse(result["frozen_distance_gates_pass"])

    def test_estimated_capture_pose_never_moves_world_reference(self):
        published = np.eye(4)
        published[:2,3] = [100.,20.]
        g = Mock()
        g.camera.return_value = (None,None,published,published)
        g.capture_pose.side_effect = AssertionError("offline reference consumed estimated pose")
        def evaluate(estimate):
            measurement = dict(xyxy=[20.,10.,80.,50.], category="vehicle", track_id="t",
                               contact_uv=[50,50], xy_m=estimate,valid=True,reason=None)
            return score_published_frame(g,VEHICLE,"s","f",[label()],[measurement],100,100)[0][0]
        aligned = evaluate([103.,24.])
        shifted = evaluate([106.,28.])
        self.assertEqual(aligned["ground_truth_xy_m"],shifted["ground_truth_xy_m"])
        self.assertEqual((aligned["error_m"],shifted["error_m"]),(0.,5.))
        self.assertEqual(shifted["sensor_distance_m"],5.)

    def test_pair_requires_unique_side_id_and_keeps_unseen(self):
        pair = {"vehicle_sequence":"v","vehicle_frame":"vf","infrastructure_frame":"if"}
        co = dict(label(),veh_frame_id="vf",inf_frame_id="if",veh_track_id="11",inf_track_id="-1",
                  veh_token="lidar-t-v",inf_token="-1")
        ref = dict(gt_track_id="11",camera_token="different-camera-token",track_id="local11",valid_projection=True)
        rows, ambiguous = pair_references([co],[ref,ref],[],pair=pair,vehicle_time=2.,roadside_time=1.)
        self.assertEqual(len(rows),1)
        self.assertFalse(ambiguous)
        self.assertIsNone(rows[0]["vehicle_track_id"])
        self.assertIsNone(rows[0]["roadside_usable_s"])
        self.assertEqual(rows[0]["vehicle_excluded_reason"],"ambiguous_side_identity")
        rows, _ = pair_references([co],[ref],[],pair=pair,vehicle_time=2.,roadside_time=1.)
        self.assertEqual(rows[0]["vehicle_track_id"],"local11")
        self.assertIsNone(rows[0]["vehicle_usable_s"])

    def test_raw_track_needs_current_retained_box_and_namespace(self):
        ns = TrackNamespace("vehicle","vehicle-side","ep")
        raw = dict(class_id="cyclist",xyxy=[1.,3.,4.,7.],score=.9)
        t = dict(raw,track_id="L",timestamp_s=1.,frame_id="f",confirmed=True,missed_frames=0,age_frames=6,
                 namespace=dict(source_id="spd",sensor_id=ns.sensor_id,episode_id="ep"))
        obs = dict(source_id=f"{WEIGHT_SHA}/key",detections=[dict(raw, original_class="cyclist",raw_index=0,
                                                                   class_id="vulnerable_road_user")])
        row = dict(key="key",detections=[raw],tracks=[t],vru_observation=obs)
        tracks, _ = select_current_tracks(row,ns,"f",1.)
        self.assertEqual(tracks[0].class_id,"vulnerable_road_user")
        row["irrelevant_hidden_ground_truth"] = [1,2,3]
        self.assertEqual(tracks,select_current_tracks(row,ns,"f",1.)[0])
        row["vru_observation"]["detections"] = []
        self.assertEqual(select_current_tracks(row,ns,"f",1.)[1][0]["reason"],"no_retained_same_frame_detection_iou50")
        row["tracks"][0]["namespace"]["sensor_id"] = "another"
        with self.assertRaisesRegex(ValueError,"source/time"):
            select_current_tracks(row,ns,"f",1.)
