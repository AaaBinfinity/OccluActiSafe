"""将 SPD 单侧、在源端截止前可用的真实测量还原为 N21 RC-STGT 的输入图。"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from occluactisafe.data.spd_perception import CLASS_MAP
from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE, SPDGeometry, transform
from occluactisafe.evaluation.projection_metrics import COARSE, records
from occluactisafe.evaluation.spd_forecast_sources import DEV_FILES, N18, verified
from occluactisafe.evaluation.spd_shutter_reference import bottom_lidar
from .hivt_data import ACTORS, LANES, STEPS, CityLanes, digest_json, scene_inputs
from .rc_data import FIELDS
from .rc_lane_relations import RoadRelations
from .spd_window import STEP, TOL, Point, input_digest, local, nearest


NODES = Path("artifacts/节点资料")
INPUT = NODES / "N22_预测模型统一比较/02_运行产物/n22_spd_forecast_input_e93492c3efc246c9989aad16755b1bb4"
SCALER = NODES / "N21_可靠性时空图预测/02_运行产物/n21_tfd_input_20261206_v1/manifest.json"
RECEIPT_SHA = "367f517806a7e78ddb7065f3e3da8c4bb69ea2161e47d8658f68182beb2dc731"
SCALER_SHA = "e4c83293b521d6cfbc87251387c8394b55631f913c993390a2574d2d8aa40241"
MAP_SHA = {
    "yizhuang06": "0b9a2a53f8212bb6dd20ecd5a3f521903199bb54fa454db5931560c993c96789",
    "yizhuang09": "8660655ae17d4b238645fffe8fc942f0313c2f89530e8cda1459aff93d3dd6d7",
    "yizhuang10": "37e81c1dad22da279f919751b220ad6a3ca6bbb0ca78c00badfc6728ec7c2961",
    "yizhuang13": "788702a23cb47a498c84c0e1c11b3411718819302c5ffe8657e77c3f163f7fe7",
    "yizhuang08": "825dfbd8e0bd193403ef6e0707c7cc87ebbd51cefad23be2d14f9265720499b4",
}
SOURCE_SLOT = {VEHICLE: 0, ROADSIDE: 1}
CATEGORY = {"vehicle": 0, "vulnerable_road_user": 3}


def sample_track(points, anchor, cutoff, key):
    prefix = key.rsplit("_", 1)[0] + "_"
    low = anchor - (STEPS - 1) * STEP - TOL
    visible = {}
    for t, entries in points.items():
        if low <= t <= anchor:
            available = [p for p in entries if p.capture_us == t and t <= p.ready_us <= cutoff
                         and p.frame.startswith(prefix)]
            if available:
                visible[t] = available
    if len(visible.get(anchor, ())) != 1 or visible[anchor][0].frame != key:
        return None
    times = sorted(visible)
    selected = []
    for i in range(1 - STEPS, 1):
        t = nearest(times, anchor + i * STEP)
        chosen = visible.get(t, ())
        selected.append(chosen[0] if len(chosen) == 1 else None)
    return selected


def make_graph(row, timelines, lanes, relations, mean, scale):
    """建立含 batch 维的单图。每个来源时间线只接受本侧逐帧原观测。"""
    if row["side"] not in SOURCE_SLOT:
        raise ValueError("未知 SPD 观测来源")
    slot = SOURCE_SLOT[row["side"]]
    key, track = row["key"], row["source_track_id"]
    if not key.startswith(f"spd_{row['side']}_{row['sequence']}_") or row["arm"] not in ("rgb", "reference"):
        raise ValueError("源帧身份或输入臂有误")
    anchor, cutoff = row["capture_us"], row["cutoff_source_replay_us"]
    pose = np.asarray(row["pose"], dtype=np.float64)
    if cutoff < anchor or not 0 <= anchor - row["pose_source"]["pose_us"] <= 200_000:
        raise ValueError("源端截止或自车历史位姿非法")
    if row["arm"] == "reference":
        cutoff = anchor  # 发布标注参考于各自采集时刻提供，独立于 RGB 处理耗时。
    ids, samples = [], []
    for name, points in timelines.items():
        selected = sample_track(points, anchor, cutoff, key)
        if selected is not None:
            ids.append(name)
            samples.append(selected)
    if track not in ids:
        raise ValueError("目标在当前源帧没有唯一可用测量")
    target = samples[ids.index(track)]
    archived = row["history"]
    if len(archived) != STEPS or any(p is None for p in target):
        raise ValueError("目标原始50步历史不完整")
    for p, original in zip(target, archived):
        if ((p.frame, p.capture_us, p.ready_us) !=
            (original["frame"], original["capture_us"], original["source_available_us"]) or
            not np.allclose(p.xy, original["xy_m"], rtol=0, atol=1e-8)):
            raise ValueError("重建的目标原始历史与冻结输入不符")
    seen = np.array([[p is not None for p in history] for history in samples])
    world_xy = np.zeros((len(ids), STEPS, 2), dtype=np.float64)
    for i, history in enumerate(samples):
        world_xy[i, seen[i]] = [p.xy for p in history if p is not None]
    local_xy = local(world_xy, pose)
    base, actors, segments, candidates = scene_inputs(local_xy, seen, ids, track, pose, lanes)
    if not len(segments):
        raise ValueError("当前合法目标及邻居50米内没有发布的地图段")
    raw = np.zeros((ACTORS, STEPS, 2, 8), dtype=np.float32)
    known = np.zeros_like(raw, dtype=bool)
    delta_t = np.zeros((ACTORS, STEPS, 2), np.float32)
    categories = np.full(ACTORS, 3, dtype=np.int64)
    evidence = []
    for j, actor in enumerate(actors):
        obs = np.flatnonzero(seen[actor])
        points = [samples[actor][i] for i in obs]
        ts = np.array([p.capture_us for p in points], dtype=np.int64)
        xy = local_xy[actor, obs] - base["target_origin"]
        raw[j, obs, slot, :2] = xy
        known[j, obs, slot, :2] = True
        dt = np.diff(ts) * 1e-6
        if np.any(dt <= 0) or points[-1].category not in CATEGORY.values():
            raise ValueError("轨迹原始采集时序或类别非法")
        velocity = np.diff(xy, axis=0) / dt[:, None]
        raw[j, obs[1:], slot, 2:4] = velocity
        raw[j, obs[2:], slot, 4:6] = np.diff(velocity, axis=0) / dt[1:, None]
        known[j, obs[1:], slot, 2:4] = True
        known[j, obs[2:], slot, 4:6] = True
        delta_t[j, obs[1:], slot] = dt
        categories[j] = points[-1].category
        evidence.append({"track_id": ids[actor], "history": [
            {"slot": int(i), "frame": p.frame, "capture_us": p.capture_us, "available_us": p.ready_us,
             "xy_m": list(p.xy), "category": p.category} for i, p in zip(obs, points)]})
    mean, scale = np.asarray(mean, dtype=np.float32), np.asarray(scale, dtype=np.float32)
    if (mean.shape != (12,) or scale.shape != (12,) or not np.isfinite([mean, scale]).all()
            or (scale <= 0).any()):
        raise ValueError("训练集的十二字段变换不合法")
    features = np.zeros((*raw.shape[:-1], 12), dtype=np.float32)
    valid = np.zeros_like(features, dtype=bool)
    features[..., :8] = np.where(known, (raw - mean[:8]) / scale[:8], 0)
    valid[..., :8] = known
    observed = known[..., 0]
    valid[..., 8] = observed
    # 原采集状态未外推；RGB质量/协方差在TFD训练中没有有效样本，保留其未知掩码。
    age = np.zeros_like(delta_t)
    current = raw[:, -1, slot]
    lane_ids, conflict, conflict_known = relations.relations(world_xy[actors, -1], ACTORS)
    lane_known = (lane_ids[:, None] >= 0) & (lane_ids[None, :] >= 0)
    lane_vectors = np.zeros((LANES, 2, 12), dtype=np.float32)
    starts, vectors = base["lane_positions"], base["lane_vectors"]
    lane_vectors[:, 0, :2] = starts
    lane_vectors[:, 1, :2] = starts + vectors
    lane_vectors[:, :, 2:4] = vectors[:, None]
    for column, field in enumerate(("is_intersections", "turn_directions", "traffic_controls"), 4):
        lane_vectors[:, :, column] = base[field][:, None]
    one = dict(features=features, feature_mask=valid, state_mask=observed.copy(), observed_mask=observed,
               sample_dt=delta_t, age_sec=age, history_times=np.arange(1-STEPS, 1, dtype=np.float32)*.1,
               agent_mask=observed.any(axis=(1, 2)), anchor_position=current[:, :2], anchor_velocity=current[:, 2:4],
               anchor_velocity_known=known[:, -1, slot, 2], anchor_heading=np.zeros(ACTORS, np.float32),
               anchor_heading_known=np.zeros(ACTORS, bool), anchor_age=age[:, -1, slot],
               anchor_age_known=observed[:, -1, slot], categories=categories,
               size_m=np.zeros((ACTORS, 2), np.float32), size_mask=np.zeros((ACTORS, 2), bool),
               same_lane=(lane_ids[:, None] == lane_ids[None, :]) & lane_known, same_lane_known=lane_known,
               conflict=conflict, conflict_known=conflict_known, lane_vectors=lane_vectors,
               lane_mask=np.repeat(base["lane_mask"][:, None], 2, axis=1), target_origin=base["target_origin"])
    batch = {k: v[None] for k, v in one.items()}
    audit = dict(source_slot=slot, chosen_track_ids=[ids[i] for i in actors], lane_segment_indices=segments.tolist(),
                 neighbor_candidates=candidates, actor_history=evidence, history_sha256=digest_json(evidence),
                 anchor_us=anchor, eligibility_cutoff_us=cutoff, pose_source=row["pose_source"],
                 pose=pose.tolist(), graph_sha256=input_digest(batch), original_input_sha256=row.get("input_sha256"))
    return batch, audit


@lru_cache(maxsize=1)
def site_maps(directory, site):
    name = site + ".json"
    path = verified(directory / name, MAP_SHA[site])
    lanes = CityLanes.from_files([path])
    if lanes.sources != {name: MAP_SHA[site]}:
        raise ValueError("读取静态地图期间其内容发生变化")
    return lanes, RoadRelations.from_files(directory, lanes.sources.items())


class HistoricalReference(SPDGeometry):
    """独立标注臂使用的单侧测量和标定；每个读取文件均核对原 N22 哈希。"""
    def __init__(self, root, identities):
        self.identities = identities
        super().__init__(root)

    def document(self, path):
        key = Path(path).relative_to(self.root).as_posix()
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.identities[key]:
            raise ValueError(f"标注参考原始文件身份改变：{key}")
        return json.loads(raw)

    @lru_cache(maxsize=512)
    def frame_points(self, key, ts):
        _, side, seq, fid = key.split("_")
        record = self.rows[side, seq, fid]
        if int(record["image_timestamp"]) != ts:
            raise ValueError("官方采集时间与源端时钟不符")
        labels = self.document(self.base / side / record["label_camera_std_path"])
        extrinsic = "calib_lidar_to_camera_path" if side == VEHICLE else "calib_virtuallidar_to_camera_path"
        # 直接读静态雷达到相机的外参，杜绝借用晚于图像时刻的本车导航姿态。
        lidar_to_cam = transform(self.document(self.base / side / record[extrinsic]))
        if side == VEHICLE:
            try:
                pose = self.capture_pose(seq, fid)[0]
            except ValueError as exc:
                if str(exc) in {"no_past_pose", "capture_pose_support_unavailable", "capture_pose_support_gap"}:
                    return ()
                raise
        else:
            pose = self.camera(side, seq, fid)[2]
        chosen = []
        for label in labels:
            category = COARSE.get(CLASS_MAP.get(label["type"]))
            if category in CATEGORY:
                xy = (pose @ (lidar_to_cam @ bottom_lidar(label)))[:2]
                chosen.append((str(label["track_id"]), Point(ts, ts, tuple(xy), CATEGORY[category], key)))
        return chosen


class SPDGraphSource:
    """面向已封存的 N22 登记行；RGB 实例不打开官方标签或任何配对/未来文件。"""
    def __init__(self, dataset_root, arm):
        if arm not in {"rgb", "reference"}:
            raise ValueError("不支持的 SPD 历史输入臂")
        self.arm = arm
        root = Path(dataset_root).resolve(strict=True)
        directory = root / INPUT
        self.maps = root / "V2X-Seq-SPD/V2X-Seq-SPD/maps"
        receipt = json.loads(verified(directory / "预测输入与全对象资格核验.json", RECEIPT_SHA).read_bytes())
        hashes = receipt["checksums"]
        manifest = json.loads(verified(root / SCALER, SCALER_SHA).read_bytes())
        scale = manifest["identity"]["train_scaler"]
        if manifest["status"] != "completed" or scale["fit_role"] != "train" or tuple(scale["fields"]) != FIELDS:
            raise ValueError("原训练集变换的字段或用途有误")
        self.mean, self.scale = scale["mean"], scale["scale"]
        # 两臂同文件封存，先验整文件字节哈希，仅解码本臂原行。
        ledger = "逐个预测输入及真实来源.jsonl"
        self.registered = {}
        with verified(directory / ledger, hashes[ledger]).open("rb") as stream:
            marker = f'"arm":"{arm}"'.encode()
            for line in stream:
                if marker not in line[:80]:
                    continue
                row = json.loads(line)
                if row["arm"] != arm:
                    raise ValueError("冻结行的来源与登记不符")
                self.registered[row["index"]] = digest_json(row)
        if len(self.registered) != (480 if arm == "rgb" else 900):
            raise ValueError("登记的原始输入数改变")
        self.identities = {"n22_receipt": RECEIPT_SHA, "input_ledger": hashes[ledger],
                           "n21_scaler_manifest": SCALER_SHA, "maps": MAP_SHA.copy()}
        self.frames = {}
        self.groups = defaultdict(list)
        base = root / N18 / "spd"
        clock = "逐帧双侧时钟与内外参.jsonl"
        self.identities["development_clock"] = DEV_FILES[clock]
        for row in records(verified(base / clock, DEV_FILES[clock])):
            if row["site"] not in MAP_SHA or row["site"] == "yizhuang08":
                raise ValueError("冻结开发帧包含其他路口")
            self.add_frame(row["key"], int(row["capture_us"]), round(row["replay_source_available_s"] * 1e6),
                           row["site"], "known_site_development")
        if len(self.frames) != 4275:
            raise ValueError("开发源时钟帧数有误")
        self.by_frame = {}
        self.reference = None
        if arm == "rgb":
            observations = "真实像素轨迹与投影审计.jsonl"
            self.identities["development_projection"] = DEV_FILES[observations]
            for row in records(verified(base / observations, DEV_FILES[observations])):
                key = row["key"]
                ts = self.frames[key][0]
                if key in self.by_frame:
                    raise ValueError("像素轨迹帧重复")
                self.by_frame[key] = [
                    (p["track_id"], Point(ts, round(p["source_available_s"] * 1e6), tuple(p["xy_m"]),
                                          CATEGORY[p["category"]], key)) for p in row["tracks"] if p["valid"]]
            if self.by_frame.keys() != self.frames.keys():
                raise ValueError("像素轨迹与开发时钟的帧集合不同")
        else:
            verification = "独立验证逐框实际标定与定位.jsonl"
            self.identities["validation_clock"] = hashes[verification]
            for row in records(verified(directory / verification, hashes[verification])):
                self.add_frame(row["key"], row["capture_us"], row["ready_us"], "yizhuang08", "model_val")
            if len(self.frames) != 7160:
                raise ValueError("验证源时钟帧数有误")
            name = "实际读取的SPD标定与标签哈希.json"
            self.identities["reference_sources"] = hashes[name]
            self.reference = HistoricalReference(root / "V2X-Seq-SPD",
                                                 json.loads(verified(directory / name, hashes[name]).read_bytes()))
        for group in self.groups.values():
            group.sort()

    def add_frame(self, key, ts, ready, site, role):
        prefix, side, seq, _ = key.split("_")
        if prefix != "spd" or key in self.frames or side not in SOURCE_SLOT or ready < ts:
            raise ValueError("源帧重复或时间/身份非法")
        self.frames[key] = (ts, ready, site, role)
        self.groups[site, side, seq].append((ts, key))

    def graph(self, row, *, extra_points=()):
        """负控点也必须经过与正式观测相同的时间、来源与唯一身份筛选。"""
        required = ("index", "arm", "key", "source_track_id", "capture_us", "cutoff_source_replay_us",
                    "pose", "pose_source", "history", "input_sha256", "role", "side", "sequence")
        if row["arm"] != self.arm or self.registered.get(row["index"]) != digest_json({k:row[k] for k in required}):
            raise ValueError("输入行不属于本臂冻结清单")
        anchor, ready, site, role = self.frames[row["key"]]
        if (anchor, ready, role) != (row["capture_us"], row["cutoff_source_replay_us"], row["role"]):
            raise ValueError("输入行与源端帧时钟不符")
        group = self.groups[site, row["side"], row["sequence"]]
        lo = bisect_left(group, (anchor - (STEPS - 1) * STEP - TOL, ""))
        hi = bisect_right(group, (anchor, "\uffff"))
        timelines = defaultdict(lambda: defaultdict(list))
        for ts, key in group[lo:hi]:
            observations = self.by_frame[key] if self.arm == "rgb" else self.reference.frame_points(key, ts)
            for identity, measurement in observations:
                timelines[identity][ts].append(measurement)
        for identity, measurement in extra_points:
            if measurement.capture_us <= anchor and measurement.ready_us <= (
                    ready if self.arm == "rgb" else anchor):
                raise ValueError("负控只接收真实决策截止尚不可见的替换测量")
            timelines[identity][measurement.capture_us].append(measurement)
        lanes, relations = site_maps(self.maps, site)
        batch, audit = make_graph(row, timelines, lanes, relations, self.mean, self.scale)
        audit.update(site=site, site_map_sha256=MAP_SHA[site], scaler_manifest_sha256=SCALER_SHA,
                     source_arm=self.arm, role=role, registry_index=row["index"], key=row["key"],
                     actor_measurements_reference="source_end_replay" if self.arm == "rgb" else "causal_annotation_history")
        return batch, audit
