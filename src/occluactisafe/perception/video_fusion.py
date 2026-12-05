"""N18 视频观测适配。像素框的地面接点作为独立参考点进入 N09。"""
from dataclasses import replace
from itertools import groupby

from occluactisafe.common.clock import Timestamp
from occluactisafe.common.schemas import ObservationPacket, SourceTrack
from occluactisafe.communication.protocol import finite
from occluactisafe.fusion.history import FusionHistory
from .projection import bottom_contact
from .types import PixelTrack, TrackNamespace


def project_frame(tracks, *, namespace: TrackNamespace, frame_id: int, capture_s: float,
                  width: int, height: int, usable_s: float, clock_domain: str, map_id: str,
                  coordinate_frame_id: str, projector, map_version="1", pixel_frame_id=None):
    """投影同一采集帧。usable_s 是源处理完成时刻；接收端可用时刻由 N08 给出。

    projector 使用调用方与本帧绑定的标定。逐框审计返回无效/截断原因，空帧保留。
    pixel_frame_id 可保留前导零或非数值的原始帧名，frame_id 是对应的 N02 整数。
    """
    finite(capture_s, "capture_s")
    finite(usable_s, "usable_s", minimum=capture_s)
    if not isinstance(namespace, TrackNamespace):
        raise ValueError("需要 N16 轨迹命名空间")
    if type(frame_id) is not int or frame_id < 0:
        raise ValueError("需要非负整数帧号")
    if not all(type(v) is int and v > 0 for v in (width, height)):
        raise ValueError("无效原图尺寸")
    original_frame = str(frame_id) if pixel_frame_id is None else str(pixel_frame_id)
    observations, audit = [], []
    seen_ids = set()
    for track in tracks:
        if (not isinstance(track, PixelTrack) or track.namespace != namespace
                or track.frame_id != original_frame or track.timestamp_s != capture_s):
            raise ValueError("轨迹与当前采集帧/时刻/来源不一致")
        if track.track_id in seen_ids:
            raise ValueError("同一帧包含重复的来源轨迹 ID")
        seen_ids.add(track.track_id)
        row = {"source_id": namespace.source_id, "sensor_id": namespace.sensor_id,
               "episode_id": namespace.episode_id, "frame_id": original_frame,
               "track_id": track.track_id, "category": track.class_id,
               "xyxy": list(track.xyxy), "score": track.score, "capture_s": capture_s,
               "source_available_s": usable_s, "contact_uv": None, "xy_m": None,
               "covariance_m2": None, "valid": False, "reason": None}
        audit.append(row)
        if not track.confirmed or track.missed_frames != 0:
            row["reason"] = "not_current_confirmed_measurement"
            continue
        try:
            row["contact_uv"] = bottom_contact(track.xyxy, width, height)
        except ValueError as exc:
            row["reason"] = str(exc)
            continue
        projection = projector(row["contact_uv"])
        if not projection.valid:
            row["reason"] = projection.reason
            continue
        x, y = projection.xy_m
        observation = SourceTrack(
            source_track_id=track.track_id, source_id=namespace.source_id,
            session_id=namespace.episode_id, sensor_id=namespace.sensor_id,
            category=track.class_id, role="target", clock_domain=clock_domain,
            coordinate_frame_id=coordinate_frame_id, reference_point="bbox_ground_contact",
            observation_time=capture_s, last_seen_time=capture_s, source_available_time=usable_s,
            state_time=capture_s, x=x, y=y, vx=None, vy=None, yaw=None, length=None, width=None,
            size_source="unmeasured", size_uncertainty=None, covariance_xy=projection.covariance_m2,
            observed_mask=True, state_valid_mask=True, size_valid=False, velocity_valid=False,
            yaw_valid=False, quality=track.score)
        observations.append(observation)
        row.update(valid=True, xy_m=projection.xy_m, covariance_m2=projection.covariance_m2)
    packet = ObservationPacket(map_id, map_version, coordinate_frame_id, frame_id, clock_domain,
                               capture_s, usable_s, tuple(observations))
    return packet, audit


class VideoFusion:
    """无接收策略时为源端观测汇聚回放；车端模式只允许本地包及 N08 可用消息。"""

    def __init__(self, episode_id, clock_domain, map_id, coordinate_frame_id, *,
                 map_version="1", receiver_policy=None):
        self.history = FusionHistory(episode_id=episode_id, clock_domain=clock_domain,
                                     map_id=map_id, map_version=map_version,
                                     coordinate_frame_id=coordinate_frame_id,
                                     receiver_policy=receiver_policy)

    def step(self, now_s, packets=(), *, received=()):
        now = Timestamp(now_s, self.history.clock_domain)
        local, rejected = [], []
        for packet in packets:
            if (isinstance(packet, ObservationPacket) and packet.clock_domain == now.clock_domain
                    and packet.source_available_time <= now_s):
                if any(t.session_id != self.history.episode_id for t in packet.tracks):
                    rejected.append({"reason": "video_episode_mismatch"})
                    continue
                policy = self.history.receiver_policy
                if policy and any(t.source_id != policy.recipient_id for t in packet.tracks):
                    rejected.append({"reason": "remote_video_requires_received_message"})
                    continue
            local.append(packet)
        result = self.history.step(now, local, received=received)
        if rejected:
            result = replace(result, events=(*rejected, *result.events))
        return result


def replay_projected_frames(packets, *, episode_id, clock_domain, map_id,
                            coordinate_frame_id, map_version="1"):
    """以显式源处理完成时刻回放两个视频源。仅消费 N02 可序列化包，不接受评分标签。

    同一可用时刻的观测一起分配；结果是该回放时钟下的源级融合快照。
    原数据没有收发日志时不能据此推断真实车端收到消息的时刻。
    """
    frames = list(packets)
    for packet in frames:
        if not isinstance(packet, ObservationPacket):
            raise TypeError("回放只接受 N02 ObservationPacket")
        if (packet.clock_domain, packet.map_id, packet.map_version, packet.coordinate_frame_id) != (
                clock_domain, map_id, map_version, coordinate_frame_id):
            raise ValueError("回放包与声明的时钟或地图不一致")
    fusion = VideoFusion(episode_id, clock_domain, map_id, coordinate_frame_id, map_version=map_version)
    frames.sort(key=lambda frame: frame.source_available_time)
    for now, batch in groupby(frames, key=lambda frame: frame.source_available_time):
        yield fusion.step(now, batch)
