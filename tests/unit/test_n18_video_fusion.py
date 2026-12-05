"""N18 视频投影、合法消息和离线目标配对的机制测试。"""
from dataclasses import replace
import unittest

import numpy as np

from occluactisafe.common.schemas import ObservationMessage, ObservationPacket, ReceivedMessage
from occluactisafe.communication.validation import ReceiverPolicy
from occluactisafe.perception.participants import geometry_from_track
from occluactisafe.perception.projection import project_fixed
from occluactisafe.perception.types import PixelTrack, TrackNamespace
from occluactisafe.perception.video_fusion import VideoFusion, project_frame, replay_projected_frames
from occluactisafe.perception.video_pairing import audit_associations, evaluate_paired_discovery


EPISODE = "n18-fixture"
CLOCK = "n18-fixture-clock"
MAP = "known-flat-junction"
FRAME = "junction-enu"
VRU = "vulnerable_road_user"


def video_packet(source, capture, *, frame=1, ready=None, tracks=(("vru", 50., VRU),)):
    namespace = TrackNamespace(source, "camera", EPISODE)
    pixels = tuple(PixelTrack(local, (x-3, 10., x+3, 25.), cls, .9, capture, str(frame),
                              namespace, True, 1, 0) for local, x, cls in tracks)
    return project_frame(pixels, namespace=namespace, frame_id=frame, capture_s=capture,
                         width=320, height=240, usable_s=capture if ready is None else ready,
                         clock_domain=CLOCK, map_id=MAP, coordinate_frame_id=FRAME,
                         projector=lambda uv: project_fixed(uv, np.diag([.1, .1, 1.])))


def received(packet, usable, *, expiry=3.):
    message = ObservationMessage("1.0", "observation", "roadside", EPISODE, packet.frame_id,
                                 "vehicle", MAP, "1", FRAME, packet.frame_id, CLOCK,
                                 packet.observation_time, packet.source_available_time,
                                 packet.source_available_time, packet.source_available_time,
                                 expiry, packet.tracks)
    return ReceivedMessage(message, min(usable, packet.source_available_time + .1), usable, CLOCK)


def receiver():
    policy = ReceiverPolicy("vehicle", MAP, "1", FRAME, CLOCK, {"roadside": EPISODE})
    return VideoFusion(EPISODE, CLOCK, MAP, FRAME, receiver_policy=policy)


def scored_row(target, *, frame="0", vehicle=None, roadside=None,
               vehicle_time=None, roadside_time=None):
    return dict(sequence_id=EPISODE, target_id=target, frame_id=frame, common_start_s=0.,
                vehicle_track_id=vehicle, roadside_track_id=roadside,
                vehicle_usable_s=vehicle_time, roadside_usable_s=roadside_time)


def discovery_case(roadside_usable):
    road, _ = video_packet("roadside", 1., tracks=(("r7", 50., VRU), ("r8", 180., "vehicle")))
    car, _ = video_packet("vehicle", 2., tracks=(("v2", 50., VRU),))
    record = received(road, roadside_usable)
    engine = receiver()
    first = {}
    snapshots = []
    for now in (0., 1.1, 1.2, 2., 2.2):
        result = engine.step(now, [car] if now == 2. else (), received=[record])
        snapshots.append(result.to_dict())
        for agent in result.agents:
            for source in agent["sources"]:
                source_id, local_id = source["key"][1], source["key"][-1]
                first.setdefault((source_id, local_id), now)
    rows = [scored_row("matched", vehicle="v2", roadside="r7",
                       vehicle_time=first.get(("vehicle", "v2")), roadside_time=first.get(("roadside", "r7"))),
            scored_row("road_only", roadside="r8", roadside_time=first.get(("roadside", "r8"))),
            scored_row("unseen")]
    return {"input": [car.to_dict(), record.to_dict()], "snapshots": snapshots,
            "offline_rows": rows, "evaluation": evaluate_paired_discovery(rows, common_clock_verified=True)}


class VideoFusionTests(unittest.TestCase):
    def test_first_usable_at_1_2_vs_2_0_and_neither_in_denominator(self):
        case = discovery_case(1.2)
        report = case["evaluation"]
        rows = {r["target_id"]: r for r in report["targets"]}
        self.assertEqual(rows["matched"]["first_vehicle_usable_s"], 2.)
        self.assertEqual(rows["matched"]["first_cooperative_usable_s"], 1.2)
        self.assertAlmostEqual(rows["matched"]["lead_s"], .8)
        self.assertIsNone(rows["road_only"]["lead_s"])
        self.assertIsNone(rows["unseen"]["lead_s"])
        self.assertEqual(report["source_discovery_groups"],
                         {"both_sources": 1, "vehicle_only": 0, "roadside_only": 1, "neither": 1})
        self.assertEqual(report["comparable_targets"], 1)
        self.assertEqual(report["source_union_discovery"]["denominator"], 3)
        self.assertEqual(report["vehicle_tracking_coverage"]["numerator"], 1)
        self.assertEqual(report["source_union_tracking_coverage"]["numerator"], 2)
        self.assertFalse(case["snapshots"][1]["agents"])
        self.assertEqual(len(case["snapshots"][-1]["agents"]), 2)
        self.assertEqual(sorted(len(a["sources"]) for a in case["snapshots"][-1]["agents"]), [1, 2])

    def test_delayed_2_2s_does_not_appear_at_1_2s(self):
        case = discovery_case(2.2)
        self.assertFalse(case["snapshots"][2]["agents"])
        self.assertEqual(len(case["snapshots"][3]["agents"]), 1)
        rows = {r["target_id"]: r for r in case["evaluation"]["targets"]}
        self.assertEqual(rows["matched"]["first_cooperative_usable_s"], 2.)
        self.assertEqual(rows["matched"]["lead_s"], 0.)
        self.assertEqual(rows["road_only"]["first_cooperative_usable_s"], 2.2)

    def test_b02_hidden_and_future_cannot_alter_online_inputs_or_features(self):
        def run(future_x, hidden_identity):
            current, _ = video_packet("vehicle", 1.)
            future, _ = video_packet("roadside", 2., tracks=(("r", future_x, VRU),))
            a = receiver().step(1., [current], received=[received(future, 2.2)])
            offline = {("vehicle", "camera", "vru", 1.): hidden_identity}
            audit_associations(a, offline)
            return a.input_sha256, a.feature_sha256, a.agents
        self.assertEqual(run(16., "ped-77"), run(270., "absent-or-future-identity"))

    def test_b04_short_history_and_missing_frames(self):
        for count in (1, 2, 3):
            engine = receiver()
            for i in range(count):
                capture = i * .2
                packet, _ = video_packet("vehicle", capture, frame=i*2)
                engine.step(capture, [packet])
                result = engine.step(capture + .1)
            source = result.agents[0]["sources"][0]
            self.assertEqual(source["last_seen_time"], capture)
            self.assertEqual(source["measurement_updates"], count)
            self.assertEqual([h["track"]["observed_mask"] for h in source["history"]], [True]*count)
            self.assertEqual([h["track"]["observation_time"] for h in source["history"]],
                             [j*.2 for j in range(count)])
            self.assertTrue(np.isfinite(source["state"]).all())

    def test_b05_bbox_contact_and_coarse_vru_are_distinct(self):
        vehicle, _ = video_packet("vehicle", 1., tracks=(("car", 50., "vehicle"),))
        road, _ = video_packet("roadside", 1.)
        feature = road.tracks[0]
        self.assertEqual(feature.reference_point, "bbox_ground_contact")
        self.assertEqual(feature.category, VRU)
        with self.assertRaises(ValueError):
            geometry_from_track(feature, pedestrian_radius=.3)
        engine = VideoFusion(EPISODE, CLOCK, MAP, FRAME)
        self.assertEqual(len(engine.step(1., [vehicle, road]).agents), 2)
        center = replace(vehicle, tracks=(replace(vehicle.tracks[0], category=VRU,
                                                  reference_point="geometric_center"),))
        self.assertEqual(len(VideoFusion(EPISODE,CLOCK,MAP,FRAME).step(1.,[center,road]).agents), 2)
        with self.assertRaises(ValueError):
            replace(feature, category="arbitrary_label")

    def test_b07_expired_missing_and_remote_bypass_are_not_observations(self):
        packet, _ = video_packet("roadside", 1.)
        engine = receiver()
        result = engine.step(1.2, [packet], received=[received(packet, 1.2, expiry=1.1)])
        self.assertFalse(result.agents)
        self.assertIn("remote_video_requires_received_message", [e["reason"] for e in result.events])
        self.assertTrue(any("expired" in e["reason"] for e in result.events))
        self.assertFalse(engine.step(2.).agents)

    def test_offline_audit_false_merge_missed_merge_and_unscored(self):
        road, _ = video_packet("roadside", 1., tracks=(("a",50., VRU), ("b",200., VRU)))
        car, _ = video_packet("vehicle", 1., tracks=(("c",50., VRU),))
        fused = list(replay_projected_frames([car,road], episode_id=EPISODE,
                                             clock_domain=CLOCK,map_id=MAP,coordinate_frame_id=FRAME))[0]
        gt = {("roadside","camera","a",1.): "P1", ("roadside","camera","b",1.): "P2",
              ("vehicle","camera","c",1.): "P2"}
        self.assertEqual(audit_associations(fused,gt)["counts"],
                         {"correct_merge":0,"false_merge":1,"missed_merge":1,"unscored_merge":0})
        gt[("vehicle","camera","c",1.)] = "P1"
        self.assertEqual(audit_associations(fused,gt)["counts"]["correct_merge"], 1)
        del gt[("vehicle","camera","c",1.)]
        self.assertEqual(audit_associations(fused,gt)["counts"]["unscored_merge"], 1)

    def test_unverified_clocks_or_partial_timestamp_never_yield_advantage(self):
        entry = scored_row("x", vehicle="a", roadside="b", vehicle_time=2., roadside_time=None)
        report = evaluate_paired_discovery([entry], common_clock_verified=True)
        self.assertEqual(report["comparable_targets"], 0)
        entry["roadside_usable_s"] = 1.2
        report = evaluate_paired_discovery([entry], common_clock_verified=False)
        self.assertIsNone(report["mean_verified_lead_s"])
        self.assertIsNone(report["targets"][0]["first_cooperative_usable_s"])
        self.assertEqual(report["vehicle_tracking_coverage"]["fraction"], 1.)

    def test_invalid_projections_excluded_with_reason(self):
        packet, audit = video_packet("vehicle", 1., tracks=(("p",3.,VRU),("ok",50.,VRU)))
        self.assertEqual([t.source_track_id for t in packet.tracks], ["ok"])
        self.assertEqual(audit[0]["reason"], "truncated_contact")
        self.assertIsNone(audit[0]["xy_m"])
        self.assertEqual(audit[1]["xy_m"], (5.,2.5))
        self.assertEqual(ObservationPacket.from_json(packet.to_json()), packet)

    def test_unknown_clock_rejected_and_unavailable_replay_sorted(self):
        early, _ = video_packet("vehicle", 1., ready=1.2)
        late, _ = video_packet("roadside", 1., ready=1.5)
        kwargs = dict(episode_id=EPISODE, clock_domain=CLOCK, map_id=MAP, coordinate_frame_id=FRAME)
        outputs = list(replay_projected_frames([late,early], **kwargs))
        self.assertEqual([r.state_time for r in outputs], [1.2,1.5])
        self.assertEqual([len(a["sources"]) for r in outputs for a in r.agents], [1,2])
        with self.assertRaises(ValueError):
            list(replay_projected_frames([early], **(kwargs | {"clock_domain":"unknown"})))
        with self.assertRaises(TypeError):
            list(replay_projected_frames([{"physical_gt":"x"}], **kwargs))

    def test_missing_or_duplicate_offline_frame_rows_rejected(self):
        row = scored_row("p")
        for records in ([row,row], [row | {"target_id":None}], [row | {"roadside_usable_s":1.}],
                        [row, row | {"frame_id":"1","common_start_s":1.}]):
            with self.assertRaises(ValueError):
                evaluate_paired_discovery(records,common_clock_verified=True)
