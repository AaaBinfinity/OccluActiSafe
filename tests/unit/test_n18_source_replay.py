import hashlib
import unittest

from occluactisafe.common.schemas import ObservationPacket, SourceTrack
from occluactisafe.evaluation.spd_source_replay import CLOCK, rebuild, replay_episode


def inputs(side, fid, capture, ready, x=4.):
    source = "vehicle" if side == "vehicle-side" else "roadside"
    site, seq = "site", "0001"
    episode = f"{site}-{seq}"
    frame = dict(side=side, sequence=seq, site=site, frame=fid, key=f"spd_{side}_{seq}_{fid}",
                 capture_us=round(capture*1e6), replay_source_available_s=ready)
    track = SourceTrack("local", source, episode, side, "vehicle", "target", CLOCK, "spd-world-site",
                        "bbox_ground_contact", capture, capture, ready, capture, x, 2., None, None, None,
                        None, None, "unmeasured", None, ((1.,0.),(0.,1.)), True, True, False, False, False, .9)
    packet = ObservationPacket(site, "1", "spd-world-site", int(fid), CLOCK, capture, ready, (track,))
    observed = dict(key=frame["key"], packet_sha256=hashlib.sha256(packet.to_json().encode()).hexdigest(),
                    tracks=[dict(valid=True, episode_id=episode, source_id=source, sensor_id=side,
                                 frame_id=f"{side}:{seq}:{fid}", capture_s=capture, source_available_s=ready,
                                 track_id="local", category="vehicle", xy_m=[x,2.], covariance_m2=[[1.,0.],[0.,1.]], score=.9)])
    return frame, observed


class SourceReplayTests(unittest.TestCase):
    def test_round_trip_rejects_corrupt_position_or_timestamp(self):
        frame, observed = inputs("vehicle-side", "000002", 1., 1.1)
        packet = rebuild(frame, observed)
        self.assertEqual(packet.tracks[0].x, 4.)
        with self.assertRaisesRegex(ValueError, "时钟"):
            rebuild(dict(frame, replay_source_available_s=1.2), observed)
        observed["tracks"][0]["xy_m"][0] += .1
        with self.assertRaisesRegex(ValueError, "SHA"):
            rebuild(frame, observed)

    def test_genuine_shared_clock_and_persisted_measurement_age(self):
        rows = []
        for args in [("vehicle-side", "000001", 1., 1.2), ("infrastructure-side", "000002", 1.2, 1.3)]:
            frame, observed = inputs(*args)
            rows.append((frame["key"], frame["side"], rebuild(frame, observed)))
        first, last = replay_episode("site-0001", rows)
        self.assertEqual(first["arms"]["joint"], first["arms"]["vehicle"])
        v = last["arms"]["vehicle"]["agents"][0]
        self.assertAlmostEqual(v["age_s"], .3)
        self.assertEqual(v["last_seen_time"], 1.)
        self.assertEqual(v["source_available_time"], 1.2)
        self.assertEqual(v["state_time"], last["cutoff_s"])
        self.assertEqual(v["sources"][0]["measurement_covariance_xy_m2"], ((1.,0.),(0.,1.)))
        self.assertEqual(len(last["arms"]["joint"]["agents"][0]["sources"]), 2)
        later = inputs("vehicle-side", "000004", 2., 2.3, x=100.)
        extended = rows + [(later[0]["key"], "vehicle-side", rebuild(*later))]
        self.assertEqual(list(replay_episode("site-0001", extended))[:2], [first,last])

    def test_unobserved_label_payload_and_invalid_row_do_not_change_output(self):
        frame, observed = inputs("infrastructure-side", "000002", 1., 1.1)
        original = rebuild(frame, observed)
        hidden = dict(observed["tracks"][0], valid=False, track_id="invalid",
                      hidden_xy=[-250.,40.], future_world=[[900.,40.]])
        noisy = dict(observed, tracks=observed["tracks"] + [hidden], references=[{"hidden_id":"real"}])
        self.assertEqual(original.to_json(), rebuild(frame,noisy).to_json())
        result, = replay_episode("site-0001", [(frame["key"], "infrastructure-side", original)])
        self.assertEqual(result["arms"]["vehicle"]["agents"], [])
