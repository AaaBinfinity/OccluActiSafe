"""重建 N02 观测包，在相同截止时刻独立回放单源和双源 N09，先封存再评分。"""
from collections import Counter, defaultdict
import hashlib
from itertools import groupby
import json
from pathlib import Path
import subprocess

from occluactisafe.common.schemas import ObservationPacket, SourceTrack
from occluactisafe.evaluation.projection_metrics import file_sha, records
from occluactisafe.evaluation.spd_vehicle_occlusion import MAIN_RUN, MANIFEST_SHA
from occluactisafe.perception.video_fusion import VideoFusion


CLOCK = "spd_source_replay_us"
ONLINE = "逐共同截止双臂在线状态.jsonl"
FREEZE = "离线配对前双臂输出冻结.json"
ARM_KEYS = ("vehicle", "joint")
SENSORS = {"vehicle-side": "vehicle", "infrastructure-side": "roadside"}
TRACKS = "真实像素轨迹与投影审计.jsonl"
FRAMES = "逐帧双侧时钟与内外参.jsonl"


def json_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def dump(path, row):
    with path.open("x", encoding="utf8") as stream:
        json.dump(row, stream, ensure_ascii=False, indent=2, allow_nan=False)


def verified_file(main, name):
    catalog = main / "产物清单.json"
    if file_sha(catalog) != MANIFEST_SHA:
        raise ValueError("主运行清单与指定版本不符")
    relative = "spd/" + name
    row, = [item for item in json.loads(catalog.read_bytes()) if item["path"] == relative]
    path = main / relative
    if path.stat().st_size != row["bytes"] or file_sha(path) != row["sha256"]:
        raise ValueError(f"主运行产物已改变：{relative}")
    return path, row["sha256"]


def rebuild(frame, observed):
    side, seq, fid, site = (frame[k] for k in ("side", "sequence", "frame", "site"))
    episode = f"{site}-{seq}"
    source = SENSORS[side]
    coordinate = f"spd-world-{site}"
    capture = frame["capture_us"] / 1e6
    ready = frame["replay_source_available_s"]
    if not frame["key"] == observed["key"] == f"spd_{side}_{seq}_{fid}":
        raise ValueError("源轨迹与帧时钟不匹配")
    tracks = []
    for r in observed["tracks"]:
        if (r["episode_id"], r["source_id"], r["sensor_id"], r["frame_id"], r["capture_s"], r["source_available_s"]) != (
                episode, source, side, f"{side}:{seq}:{fid}", capture, ready):
            raise ValueError("观察的源、时钟或采集帧与包不匹配")
        if not r["valid"]:
            continue
        x, y = r["xy_m"]
        tracks.append(SourceTrack(
            source_track_id=r["track_id"], source_id=source, session_id=episode, sensor_id=side,
            category=r["category"], role="target", clock_domain=CLOCK, coordinate_frame_id=coordinate,
            reference_point="bbox_ground_contact", observation_time=capture, last_seen_time=capture,
            source_available_time=ready, state_time=capture, x=x, y=y, vx=None, vy=None, yaw=None,
            length=None, width=None, size_source="unmeasured", size_uncertainty=None, covariance_xy=r["covariance_m2"],
            observed_mask=True, state_valid_mask=True, size_valid=False, velocity_valid=False, yaw_valid=False,
            quality=r["score"]))
    packet = ObservationPacket(site, "1", coordinate, int(fid), CLOCK, capture, ready, tuple(tracks))
    digest = hashlib.sha256(packet.to_json().encode("utf8")).hexdigest()
    if digest != observed["packet_sha256"]:
        raise ValueError(f"重建 N02 包 SHA 不符：{frame['key']}")
    return packet


def pack_agent(agent, measurements):
    sources = []
    for view in agent["sources"]:
        key = view["key"]
        measurement = measurements[tuple(key), view["observation_time"]]
        source = {k: view[k] for k in ("key", "observation_time", "last_seen_time", "source_state_time",
                                        "source_available_time", "state_time", "age_s", "measurement_updates")}
        source.update(measurement_xy_m=[measurement.x, measurement.y],
                      measurement_covariance_xy_m2=measurement.covariance_xy, xy_m=view["state"][:2],
                      covariance_xy_m2=[r[:2] for r in view["covariance"][:2]])
        if not source["observation_time"] <= source["source_available_time"] <= source["state_time"]:
            raise ValueError("N09 来源快照跨过共同截止")
        sources.append(source)
    representative, = [s for s in sources if s["key"] == agent["representative_key"]]
    return dict(unified_id=agent["unified_id"], representative_key=agent["representative_key"],
                state=agent["state"], xy_m=agent["state"][:2],
                covariance_xy_m2=[r[:2] for r in agent["covariance"][:2]], state_time=agent["state_time"],
                last_seen_time=agent["last_seen_time"], age_s=agent["state_time"]-agent["last_seen_time"],
                observation_time=representative["observation_time"], source_available_time=representative["source_available_time"],
                sources=sources)


def replay_episode(episode, packet_rows):
    """截止时间仅由本序列源包的可用时刻确定；两臂均含只有路侧新到达的时钟步。"""
    site, seq = episode.rsplit("-", 1)
    engines = {arm: VideoFusion(episode, CLOCK, site, f"spd-world-{site}") for arm in ARM_KEYS}
    measurements = {}
    ordered = sorted(packet_rows, key=lambda row: row[2].source_available_time)
    for cutoff, grouped in groupby(ordered, key=lambda row: row[2].source_available_time):
        batch = list(grouped)
        for _, _, packet in batch:
            for track in packet.tracks:
                key = (episode, track.source_id, track.session_id, track.sensor_id, track.source_track_id)
                measurements[key, track.observation_time] = track
        arms = {}
        for arm, engine in engines.items():
            packets = [packet for _, sensor, packet in batch if arm == "joint" or sensor == "vehicle-side"]
            state = engine.step(cutoff, packets)
            arms[arm] = dict(input_sha256=state.input_sha256, agents=[pack_agent(a, measurements) for a in state.agents])
        yield dict(episode=episode, sequence=seq, cutoff_s=cutoff, frame_keys=[key for key, _, _ in batch], arms=arms)


def write_online(main, output):
    tracks, tracks_sha = verified_file(main, TRACKS)
    frames, frames_sha = verified_file(main, FRAMES)
    groups = defaultdict(list)
    seen = set()
    counts = Counter()
    with (output / "源观测包逐帧重建核验.jsonl").open("x", encoding="utf8") as log:
        for frame, observed in zip(records(frames), records(tracks), strict=True):
            packet = rebuild(frame, observed)
            key = frame["key"]
            if key in seen:
                raise ValueError("重复来源帧")
            seen.add(key)
            episode = f"{frame['site']}-{frame['sequence']}"
            groups[episode].append((key, frame["side"], packet))
            counts["verified_packets"] += 1
            counts["valid_measurements"] += len(packet.tracks)
            counts["empty_packets"] += not packet.tracks
            json_line(log, dict(key=key, valid_measurements=len(packet.tracks),
                                sha256=observed["packet_sha256"], source_available_s=packet.source_available_time))
    if len(seen) != 4275 or len(groups) != 11:
        raise ValueError("真实主运行帧或物理序列分母异常")
    online = output / ONLINE
    with online.open("x", encoding="utf8") as log:
        for episode in sorted(groups):
            for row in replay_episode(episode, groups[episode]):
                counts["common_cutoffs"] += 1
                for arm, item in row["arms"].items():
                    counts[arm + "_agents"] += len(item["agents"])
                json_line(log, row)
    repo = Path(__file__).resolve().parents[3]
    result = dict(source_run=MAIN_RUN, source_manifest_sha256=MANIFEST_SHA, input_sha256={TRACKS:tracks_sha, FRAMES:frames_sha},
                  replay_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=repo, text=True).strip(),
                  replay_source_sha256=file_sha(__file__), online_sha256=file_sha(online), counts=counts,
                  reconstructed_packets_sha256=file_sha(output / "源观测包逐帧重建核验.jsonl"),
                  time_basis="源包处理完成；所有源到达时刻作为双方共同截止，未提供道路接收时间。",
                  field_message_arrival_s=None, field_cooperative_lead_s=None)
    dump(output / FREEZE, result)
    return result


def audit_joint(main, online):
    """事后只复核主运行的联合状态；原始关联审计含离线身份，在线阶段不读此文件。"""
    original, digest = verified_file(main, "N09源端联合回放与关联审计.jsonl")
    total = snapshots = 0
    for previous, current in zip(records(original), records(online), strict=True):
        joint = current["arms"]["joint"]
        if ((current["episode"], current["cutoff_s"], joint["input_sha256"]) !=
                (previous["episode"], previous["state_time_s"], previous["input_sha256"])):
            raise ValueError("双侧复放时间或 N09 消费输入指纹与主运行不一致")
        compact = [dict(unified_id=a["unified_id"], state=a["state"], sources=[s["key"] for s in a["sources"]])
                   for a in joint["agents"]]
        if compact != previous["agents"]:
            raise ValueError(f"双侧 N09 轨迹与主运行不一致：{current['episode']}/{current['cutoff_s']}")
        total += len(compact)
        snapshots += 1
    return dict(snapshots=snapshots, verified_joint_agents=total, original_snapshots_sha256=digest)
