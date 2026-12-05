"""N18 双侧视频源的回放、事后空间误差和合作标注身份核验。"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from occluactisafe.data.adapters.spd import normalize_visible_box
from occluactisafe.data.spd_perception import CLASS_MAP
from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE, SPDGeometry
from occluactisafe.evaluation.detection_metrics import _match, box_iou
from occluactisafe.perception.types import PixelTrack, TrackNamespace
from occluactisafe.perception.video_fusion import project_frame, replay_projected_frames
from occluactisafe.perception.video_pairing import audit_associations, evaluate_paired_discovery


WEIGHT_SHA = "1af377ba4af101f93c2c602c99b78763a4954af424e96ba9129e483419403f3f"
COARSE = {"vehicle":"vehicle", "pedestrian":"vulnerable_road_user", "cyclist":"vulnerable_road_user"}
BANDS = {"0_20":.5, "20_40":1.}


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def json_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",",":"))+"\n")


def select_current_tracks(prediction, namespace, original_frame, capture_s):
    """用同帧实际保留的粗类检测核对 N16 轨迹，不用标签恢复检测或创建轨迹。"""
    mapped = prediction["vru_observation"]
    if mapped["source_id"] != f"{WEIGHT_SHA}/{prediction['key']}":
        raise ValueError("SPD prediction source identity mismatch")
    dets = []
    for item in mapped["detections"]:
        original = prediction["detections"][item["raw_index"]]
        if (original["class_id"] != item["original_class"] or original["xyxy"] != item["xyxy"]
                or original["score"] != item["score"] or COARSE[original["class_id"]] != item["class_id"]):
            raise ValueError("same-frame mapping changed raw detection")
        dets.append(SimpleNamespace(xyxy=item["xyxy"], class_id=item["original_class"]))
    current, dropped = [], []
    for t in prediction["tracks"]:
        if (t["frame_id"] != original_frame or t["timestamp_s"] != capture_s
                or t["namespace"]["episode_id"] != namespace.episode_id
                or t["namespace"]["source_id"] != "spd" or t["namespace"]["sensor_id"] != namespace.sensor_id):
            raise ValueError("raw track source/time mismatch")
        if t["confirmed"] and t["missed_frames"] == 0:
            current.append(SimpleNamespace(**t))
        else:
            dropped.append({"track_id":t["track_id"], "reason":"not_current_confirmed_measurement"})
    pairs, unused, _ = _match(current, dets, .5)
    dropped.extend({"track_id":current[i].track_id,"reason":"no_retained_same_frame_detection_iou50"}
                   for i in sorted(unused))
    result = []
    for i, j in pairs:
        t = current[i]
        result.append(PixelTrack(t.track_id, tuple(t.xyxy), COARSE[t.class_id], t.score, capture_s,
                                 original_frame, namespace, True, t.age_frames, 0))
    return result, dropped


def score_frame(labels, projections, *, lidar_world, camera_xy, width, height):
    """原相机标签的 3D 中心在源 LiDAR 坐标系，离线参考采用底面中心。"""
    truth, references, unsupported = [], [], Counter()
    for item in labels:
        fine = CLASS_MAP.get(item["type"])
        if fine not in COARSE:
            unsupported[item["type"]] += 1
            continue
        box = normalize_visible_box(item, width, height)["visible_box"]
        ordered = tuple(box[c] for c in ("xmin","ymin","xmax","ymax"))
        center = item["3d_location"]
        bottom = [center["x"],center["y"],center["z"]-item["3d_dimensions"]["h"]/2,1.]
        world = (lidar_world @ bottom)[:2]
        distance = float(np.linalg.norm(world-camera_xy))
        truth.append(SimpleNamespace(xyxy=ordered,class_id=COARSE[fine]))
        references.append({"gt_track_id":str(item["track_id"]), "camera_token":item["token"], "fine_class":fine,
                           "coarse_class":COARSE[fine], "occlusion":str(item["occluded_state"]),
                           "truncation":str(item["truncated_state"]), "gt_xyxy":ordered,
                           "ground_truth_xy_m":world.tolist(), "sensor_distance_m":distance,
                           "distance_band":"0_20" if distance < 20 else "20_40" if distance < 40 else "40_plus",
                           "track_id":None, "error_m":None, "valid_projection":False, "reason":"no_matching_track"})
    candidates = [SimpleNamespace(xyxy=item["xyxy"], class_id=item["category"]) for item in projections]
    matches, _, extras = _match(truth, candidates, .5)
    for i, j in matches:
        ref, obs = references[i], projections[j]
        error = None
        if obs["valid"]:
            error = float(np.linalg.norm(np.asarray(obs["xy_m"])-ref["ground_truth_xy_m"]))
        ref.update(track_id=obs["track_id"], matched_iou=box_iou(ref["gt_xyxy"],obs["xyxy"]),
                   contact_uv=obs["contact_uv"], projected_xy_m=obs["xy_m"],
                   valid_projection=obs["valid"], reason=obs["reason"], error_m=error)
    return references, [projections[j]["track_id"] for j in sorted(extras)], dict(unsupported)


def score_published_frame(geometry, side, seq, fid, labels, projections, width, height):
    """相机标签按快门时刻标注。此历史基准用同帧发布的 LiDAR 世界位姿近似。"""
    _, _, published_camera, published_lidar = geometry.camera(side,seq,fid)
    return score_frame(labels,projections,lidar_world=published_lidar,camera_xy=published_camera[:2,3],
                       width=width,height=height)


def _by_side_id(references):
    index = defaultdict(list)
    for row in references:
        index[row["gt_track_id"]].append(row)
    return index


def pair_references(cooperative, vehicle_refs, roadside_refs, *, pair, vehicle_time, roadside_time):
    """合作标注属于点云时刻；相机帧只通过同帧唯一的侧内 track ID 连接。"""
    by_side = {"vehicle":_by_side_id(vehicle_refs), "roadside":_by_side_id(roadside_refs)}
    counters = {side:Counter(str(x[field]) for x in cooperative) for side,field in
                (("vehicle","veh_track_id"),("roadside","inf_track_id"))}
    physical_counts = Counter(str(x["track_id"]) for x in cooperative)
    rows, ambiguous = [], []
    for label in cooperative:
        if CLASS_MAP.get(label["type"]) not in COARSE:
            continue
        pid = str(label["track_id"])
        if (not pid or pid == "-1" or physical_counts[pid] > 1):
            ambiguous.append({"target_id":pid,"token":label["token"],"reason":"ambiguous_physical_id"})
            continue
        if (label["veh_frame_id"] != pair["vehicle_frame"] or label["inf_frame_id"] != pair["infrastructure_frame"]):
            raise ValueError("official cooperative label frame mismatch")
        row = {"sequence_id":pair["vehicle_sequence"], "target_id":pid, "frame_id":pair["vehicle_frame"],
               "paired_roadside_frame":pair["infrastructure_frame"], "common_start_s":None,
               "vehicle_capture_s":vehicle_time, "roadside_capture_s":roadside_time}
        for side, prefix in (("vehicle","veh"),("roadside","inf")):
            side_id = str(label[f"{prefix}_track_id"])
            ref = by_side[side].get(side_id, [])
            if side_id == "-1":
                reason = "no_official_side_identity"
            elif len(ref) > 1 or counters[side][side_id] > 1:
                reason = "ambiguous_side_identity"
            elif not ref:
                reason = "no_same_id_camera_label"
            elif not ref[0]["valid_projection"]:
                reason = ref[0]["reason"]
            else:
                reason = None
            row.update({f"{side}_track_id":ref[0]["track_id"] if reason is None else None,
                        f"{side}_usable_s":None, f"{side}_excluded_reason":reason,
                        f"{side}_official_track_id":side_id, f"{side}_cooperative_token":label[f"{prefix}_token"],
                        f"{side}_camera_token":ref[0]["camera_token"] if len(ref)==1 else None})
        rows.append(row)
    return rows, ambiguous


def _stats(refs):
    errors = [r["error_m"] for r in refs if r["error_m"] is not None]
    return {"reference_count":len(refs), "matched_count":sum(r["track_id"] is not None for r in refs),
            "valid_count":len(errors),"miss_or_invalid_count":len(refs)-len(errors),
            "p50_m":float(np.median(errors)) if errors else None,
            "p95_m":float(np.percentile(errors,95)) if errors else None,
            "mean_m":float(np.mean(errors)) if errors else None,
            "failure_reasons":dict(Counter(r["reason"] for r in refs if r["error_m"] is None))}


def location_summary(refs):
    by_band, by_stratum = defaultdict(list), defaultdict(list)
    for row in refs:
        band = row["distance_band"]
        by_band[band].append(row)
        by_stratum[(row["side"],row["fine_class"],band,row["occlusion"])].append(row)
    bands = {name:_stats(by_band[name]) for name in (*BANDS, "40_plus")}
    for name, threshold in BANDS.items():
        group = bands[name]
        group["threshold_p95_m"] = threshold
        group["pass"] = group["p95_m"] is not None and group["p95_m"] <= threshold
    return {"all":_stats(refs), "by_distance":bands,
            "by_side_class_distance_occlusion":[dict(side=k[0],fine_class=k[1],distance_band=k[2],
                                                    occlusion=k[3],**_stats(v)) for k,v in sorted(by_stratum.items())],
            "frozen_distance_gates_pass":all(bands[name]["pass"] for name in BANDS)}


def run_spd_projection(dataset_root: Path, development_root: Path, output_dir: Path) -> dict:
    """执行 N17 V3 开发序列的空间评测，实际车内可用时刻不详时保持空值。"""
    development = Path(development_root)
    out = Path(output_dir)
    out.mkdir(exist_ok=True, parents=True)
    arm = development/"baseline"/"seed_17"
    info = json.loads((arm/"评测状态.json").read_bytes())
    if (info["status"], info["weight_sha256"], info["split"]) != ("completed",WEIGHT_SHA,"model_val"):
        raise ValueError("expected completed frozen N17 V3 development arm")
    meta_path = development/"验证数据元信息"/"逐帧数据索引.jsonl"
    preds_path = arm/"逐帧预测跟踪与计时.jsonl"
    pred_sha = file_sha(preds_path)
    catalog = json.loads((arm/"产物清单.json").read_bytes())
    if not any(f["path"] == preds_path.name and f["sha256"] == pred_sha for f in catalog):
        raise ValueError("N17 prediction hash mismatch")
    meta_sha = file_sha(meta_path)
    if meta_sha != info["data_index_sha256"]:
        raise ValueError("N17 development index hash mismatch")
    split_path = development.parents[1]/"partition"/"split.json"
    split = json.loads(split_path.read_bytes())
    dev_keys = set(split["dev_keys"])
    geometry = SPDGeometry(dataset_root)
    ground = geometry.fit_road_planes(split)
    dump(out/"拟合序列双帧路面标定.json",ground)
    training_keys = set(split["train_keys"])
    if len(dev_keys) != len(split["dev_keys"]) or dev_keys.intersection(training_keys):
        raise ValueError("development/fit identity overlap")
    # 从开发索引仅摘取构造在线输入必要的白名单元数据。2D/3D 标签在输出确定后独立读取。
    metadata = {}
    for row in records(meta_path):
        if row["domain"] != "SPD":
            continue
        if row["role"] != "model_val" or row["key"] not in dev_keys or row["key"] in metadata:
            raise ValueError("invalid development frame")
        metadata[row["key"]] = {k:row[k] for k in ("namespace","frame_id","width","height",
                                                   "timestamp_s","original_source_image","image_sha256")}
    if set(metadata) != dev_keys:
        raise ValueError("missing development metadata")
    pair_index = geometry.document(geometry.base/"cooperative"/"data_info.json")
    frames, seen = {}, set()
    packet_groups = defaultdict(list)
    scored_frames, metric_refs = {}, []
    failure_counts = Counter()
    unsupported = Counter()
    examples = {}
    unknown = {}
    pose_lags = defaultdict(list)
    clock = "spd_source_replay_us"
    from occluactisafe.perception.video_visibility import visibility_audit
    with ExitStack() as stack:
        def writer(name):
            return stack.enter_context((out/name).open("w",encoding="utf-8"))
        frame_log = writer("逐帧双侧时钟与内外参.jsonl")
        online_log = writer("真实像素轨迹与投影审计.jsonl")
        offline_log = writer("逐帧逐目标离线定位评分.jsonl")
        for pred in records(preds_path):
            if pred["domain"] != "SPD":
                continue
            key = pred["key"]
            if key in seen or key not in metadata:
                raise ValueError("unexpected/duplicate SPD prediction")
            seen.add(key)
            meta = metadata[key]
            _, side, seq, fid = key.split("_")
            episode = meta["namespace"]["episode_id"]
            site = episode.rsplit("-",1)[0]
            source = "vehicle" if side == VEHICLE else "roadside"
            source_ns = TrackNamespace(source,side,episode)
            timestamp = meta["timestamp_s"]
            official = geometry.rows[side,seq,fid]
            if timestamp != int(official["image_timestamp"])/1e6:
                raise ValueError("N17 timestamp differs from official image timestamp")
            mapper, evidence = geometry.projector(site, side, seq, fid, meta["width"], meta["height"])
            measured_ms = max(pred["vru_end_to_end_ms"], pred["detection_tracking_ms"])
            replay_time = timestamp + measured_ms/1000.
            tracks, dropped = select_current_tracks(pred,source_ns,meta["frame_id"],timestamp)
            begin = perf_counter()
            packet, projected = project_frame(tracks,namespace=source_ns,frame_id=int(fid),capture_s=timestamp,
                                              width=meta["width"],height=meta["height"],usable_s=replay_time,
                                              clock_domain=clock,map_id=site,coordinate_frame_id=f"spd-world-{site}",
                                              projector=mapper,pixel_frame_id=meta["frame_id"])
            projection_ms = (perf_counter()-begin)*1000.
            # 两段处理耗时实测均可审计；N09回放按两段之和提供源包，实际道路到达仍未知。
            replay_time += projection_ms / 1000.
            packet = replace(packet, source_available_time=replay_time,
                             tracks=tuple(replace(t,source_available_time=replay_time) for t in packet.tracks))
            for row in projected:
                row["source_available_s"] = replay_time
            packet_groups[episode].append(packet)
            frames[(side,seq,fid)] = {"timestamp":timestamp,"replay_time":replay_time,"episode":episode}
            lag_ms = (int(official["image_timestamp"])-int(official["pointcloud_timestamp"]))/1000.
            pose_lags[side].append(lag_ms)
            json_line(frame_log,dict(evidence,site=site,key=key,frame_status=pred["status"],
                                     image_minus_published_lidar_timestamp_ms=lag_ms,
                                     detection_tracking_ms=pred["detection_tracking_ms"],
                                     vru_end_to_end_ms=pred["vru_end_to_end_ms"],n18_project_frame_ms=projection_ms,
                                     replay_source_available_s=replay_time,actual_vehicle_available_s=None))
            json_line(online_log,{"key":key,"raw_tracks":len(pred["tracks"]),"tracks":projected,
                                  "dropped":dropped,"packet_sha256":hashlib.sha256(packet.to_json().encode()).hexdigest()})
            for row in (*dropped,*projected):
                if row.get("reason"):
                    failure_counts[row["reason"]] += 1
            # 这一行以下为事后评测。金标准永不进入上述相机/轨迹/单应性/融合接口。
            labels = geometry.document(geometry.base/side/official["label_camera_std_path"])
            refs, extras, others = score_published_frame(geometry,side,seq,fid,labels,projected,
                                                         meta["width"],meta["height"])
            unsupported.update(others)
            json_line(offline_log,{"key":key,"references":refs,"unmatched_prediction_tracks":extras,
                                   "out_of_scope_labels":others})
            scored_frames[(side,seq,fid)] = [
                {k:r[k] for k in ("gt_track_id","camera_token","track_id","valid_projection","reason")} for r in refs]
            metric_refs.extend(dict(side=side, **{k:r[k] for k in ("track_id","distance_band","fine_class",
                                                                   "occlusion","error_m","reason")}) for r in refs)
            example_key = f"{episode}/{side}"
            if example_key not in examples and any(r["valid_projection"] for r in refs):
                examples[example_key] = dict(key=key,source_image=meta["original_source_image"],
                                             image_sha256=meta["image_sha256"],capture_s=timestamp,
                                             observations=projected,references=refs)
                intrinsic, _, nominal_pose, _ = geometry.camera(side,seq,fid)
                used_pose = np.asarray(evidence.get("estimated_capture_camera_to_world",nominal_pose))
                unknown[example_key] = visibility_audit(intrinsic,used_pose,meta["width"],meta["height"],
                                                        geometry.planes[site],published_affine=side == ROADSIDE)
        if seen != dev_keys:
            raise ValueError("missing one or more SPD development predictions")
    dump(out/"路侧地图单应性与内参.json",geometry.road_audit)
    dump(out/"实图叠加样例索引.json",examples)
    dump(out/"代表帧视锥与未知区.json",unknown)
    comparisons, identity_failures, pair_deltas = [], [], []
    identities, paired_frames = {}, set()
    with (out/"双侧官方帧配对与时钟.jsonl").open("w",encoding="utf-8") as pair_log:
        for pair in pair_index:
            vehicle = (VEHICLE,pair["vehicle_sequence"],pair["vehicle_frame"])
            roadside = (ROADSIDE,pair["infrastructure_sequence"],pair["infrastructure_frame"])
            if vehicle not in frames and roadside not in frames:
                continue
            if vehicle not in frames or roadside not in frames:
                json_line(pair_log,dict(pair,reason="only_one_frame_in_development"))
                continue
            v, r = frames[vehicle], frames[roadside]
            delta = (r["timestamp"]-v["timestamp"])*1000.
            pair_deltas.append(delta)
            paired_frames.update((vehicle,roadside))
            json_line(pair_log,dict(pair,vehicle_capture_s=v["timestamp"],roadside_capture_s=r["timestamp"],
                                    roadside_minus_vehicle_ms=delta,both_field_receive_times_available=False))
            if v["episode"] != r["episode"]:
                raise ValueError("paired records span different physical episodes")
            cooperative = geometry.document(geometry.base/"cooperative"/"label"/f"{vehicle[-1]}.json")
            rows, failures = pair_references(cooperative,scored_frames[vehicle],scored_frames[roadside],pair=pair,
                                             vehicle_time=v["timestamp"],roadside_time=r["timestamp"])
            comparisons.extend(rows)
            identity_failures.extend(dict(vehicle_frame=vehicle[-1],**x) for x in failures)
            for row in rows:
                for side,sensor,rec in (("vehicle",VEHICLE,v),("roadside",ROADSIDE,r)):
                    track = row[f"{side}_track_id"]
                    row[f"{side}_local_replay_ready_s"] = rec["replay_time"] if track is not None else None
                    if track is not None:
                        identity = (side,sensor,track,rec["timestamp"])
                        truth = (row["sequence_id"],row["target_id"])
                        if identity in identities and identities[identity] != truth:
                            raise ValueError("one online measurement maps to two distinct physical targets")
                        identities[identity] = truth
    with (out/"共同目标逐源发现明细.jsonl").open("w",encoding="utf-8") as stream:
        for row in comparisons:
            json_line(stream,row)
    dump(out/"合作身份歧义与未配对帧.json",dict(ambiguous_official_rows=identity_failures,
                                             unpaired_frames=sorted(set(frames)-paired_frames)))
    discovery = evaluate_paired_discovery(comparisons,common_clock_verified=False)
    first_source = defaultdict(dict)
    for row in comparisons:
        key = (row["sequence_id"],row["target_id"])
        for side in ("vehicle","roadside"):
            if row[f"{side}_track_id"] is None:
                continue
            for column in ("capture_s","local_replay_ready_s"):
                field = f"{side}_{column}"
                old = first_source[key].get(field)
                first_source[key][field] = row[field] if old is None else min(old,row[field])
    for target in discovery["targets"]:
        first = first_source[target["sequence_id"],target["target_id"]]
        for side in ("vehicle","roadside"):
            for column in ("capture_s","local_replay_ready_s"):
                field = f"{side}_{column}"
                target[f"first_{field}"] = first.get(field)
    dump(out/"共同目标发现与覆盖.json",discovery)
    merge_counts = Counter()
    snapshots = 0
    with (out/"N09源端联合回放与关联审计.jsonl").open("w",encoding="utf-8") as stream:
        for episode, packets in sorted(packet_groups.items()):
            site = episode.rsplit("-",1)[0]
            for result in replay_projected_frames(packets,episode_id=episode,clock_domain=clock,map_id=site,
                                                  coordinate_frame_id=f"spd-world-{site}"):
                audit = audit_associations(result,identities)
                merge_counts.update(audit["counts"])
                snapshots += 1
                # 完整框/协方差在源观测文件，融合快照保留米制位置、来源、分配与隔离哈希。
                agents = [{"unified_id":a["unified_id"],"sources":[s["key"] for s in a["sources"]],
                           "state":a["state"]} for a in result.agents]
                json_line(stream,dict(episode=episode,agents=agents,associations=result.associations,
                                      input_sha256=result.input_sha256,**audit))
    numeric = location_summary(metric_refs)
    summary = dict(weight_sha256=WEIGHT_SHA,prediction_sha256=pred_sha,metadata_sha256=meta_sha,
                   split_sha256=file_sha(split_path),frames=len(frames),episodes=len(packet_groups),
                   location=numeric,projection_failures=dict(failure_counts),out_of_scope_labels=dict(unsupported),
                   source_discovery={k:v for k,v in discovery.items() if k!="targets"},
                   cooperative_pair_frames=len(pair_deltas),unpaired_frame_count=len(set(frames)-paired_frames),
                   ambiguous_reference_rows=len(identity_failures),source_replay_snapshots=snapshots,
                   source_replay_associations=dict(merge_counts),
                   image_minus_published_lidar_timestamp_ms={side:dict(n=len(lags),median=float(np.median(lags)),
                       min=min(lags),max=max(lags),absolute_p95=float(np.percentile(np.abs(lags),95)))
                       for side,lags in pose_lags.items()},
                   paired_capture_delta_ms={"min":min(pair_deltas),"median":float(np.median(pair_deltas)),
                                            "max":max(pair_deltas)} if pair_deltas else None,
                   verified_road_vehicle_message_arrival=False,
                   interpretation="源级回放使用两侧摄像头时间与本机双类检测/跟踪及投影耗时；外场无车路收发日志。"
                   "区分源端可发现、离线配对和实际送达。真实跨端提前量不可估计。"
                   "车端位姿由图像采集前点云帧定位因果外推，未获独立GNSS/相机快门姿态验证。"
                   "离线参考由同帧官方LiDAR到世界坐标变换独立计算。图像与点云时间差引入的姿态差异计入误差，"
                   "距离按该帧发布的相机位置到标签底面中心的水平距离分层。框底中点只近似底面中心。"
                   "二维地图的路面高程来自独立拟合序列实图三角化、水平面近似，标定区域外和截断不补点。"
                   "发布图直接使用cam_K，经独立拟合序列的立体盒重投影核查；保留原cam_D参数。"
                   "平面及跨侧未另用目标标签拟合。"
                   "发布的每对system_error_offset在时钟审计保留，名义世界坐标回放不使用配对专有修正；"
                   "误差、ID分裂和错并均计入。")
    dump(out/"实际读取数据标定与标签哈希.json",geometry.digests)
    dump(out/"真实SPD投影及配对结果.json",summary)
    return summary
