"""从 N15 已采集的 model_val 和 N17 已封存的同一批 RGB 前向复核地面投影。"""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

from occluactisafe.data.adapters.spd import sha256_file
from occluactisafe.experiments.detector_vru import count_frame, map_predictions
from occluactisafe.perception.calibration import carla_camera_to_project, fit_homography
from occluactisafe.perception.projection import (
    GroundProjection, bottom_contact, project_fixed, project_mobile, ray_ground_intersection,
)


WEIGHT_SHA = "1af377ba4af101f93c2c602c99b78763a4954af424e96ba9129e483419403f3f"
PREDICTION_SHA = "0fe98a70b1dc15c95fa8ba38b84a5e9f587bb7ebbd79a6ae45cb7cea87194b0d"
METADATA_SHA = "393d415f74fc5ebd368ae64efbeab0635460c15202bd777db2ef8570b812c4de"
CAPTURE_RUN = "n15_carla_b27b994ed8a74239ae3d4ac7ff484af6"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _write_rows(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _verify(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"SHA-256 与封存文件不符：{path}")


def _carla_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["domain"] == "CARLA":
                if row["key"] in rows:
                    raise ValueError("重复的 CARLA 样本")
                rows[row["key"]] = row
    return rows


def _fit_roadside(scene, map_points):
    sensor = scene["camera_calibration"]["路侧"]
    if scene["roadside_camera_fixed_world_pose"]["attached_to_vehicle"] is not False:
        raise ValueError("roadside_pose_not_static")
    pose = carla_camera_to_project(sensor["camera_to_carla_world"])
    local = (map_points - pose[:3, 3]) @ pose[:3, :3]
    depth = local[:, 2]
    # 使用预测与目标标注之前冻结的地图范围、道路高程、原图视域。
    select = ((depth > 3.) & (depth <= 60.) &
              (np.linalg.norm(local, axis=1) <= 60.) &
              (map_points[:, 2] < pose[2, 3]) &
              (map_points[:, 2] > pose[2, 3] - 8.))
    world = map_points[select]
    homogeneous = local[select] @ np.asarray(sensor["K"]).T
    uv = homogeneous[:, :2] / homogeneous[:, 2, None]
    inside = ((uv[:, 0] >= 0.) & (uv[:, 0] < sensor["width"])
              & (uv[:, 1] >= 0.) & (uv[:, 1] < sensor["height"]))
    uv, world = uv[inside], world[inside]
    # 交汇车道的重复 XY 只算一个控制点。多高度的重叠道路不作控制点。
    _, representatives, counts = np.unique(world[:, :2].round(4), axis=0, return_index=True,
                                            return_counts=True)
    indices = representatives[counts == 1]
    uv, world = uv[indices], world[indices]
    keep = np.ones(len(world), dtype=bool)
    keep[::5] = False
    fit = fit_homography(uv[keep], world[keep, :2], validation_image_xy=uv[~keep],
                         validation_ground_xy=world[~keep, :2], min_inliers=8)
    controls = np.flatnonzero(keep)[fit.inlier_mask]
    support = cKDTree(world[controls, :2])
    evidence = dict(camera_calibration=sensor, camera_to_project=pose.tolist(),
                    controls_xyz_project_m=world.tolist(), pixels=uv.tolist(),
                    training_indices=np.flatnonzero(keep).tolist(),
                    heldout_indices=np.flatnonzero(~keep).tolist(), inlier_indices=controls.tolist(),
                    H=fit.matrix.tolist(), heldout_errors_m=fit.validation_errors_m.tolist(),
                    validation_p95_m=float(np.quantile(fit.validation_errors_m, .95)),
                    validation_second_moment_m2=fit.validation_second_moment_m2.tolist())
    return fit, support, evidence


def _project_box(box, side, sensors, fit, support):
    if side == "vehicle":
        return GroundProjection(False, "missing_frame_capture_pose", None, None)
    if fit is None:
        return GroundProjection(False, "roadside_calibration_unavailable", None, None)
    try:
        pixel = bottom_contact(box, sensors["路侧"]["width"], sensors["路侧"]["height"])
    except ValueError as error:
        return GroundProjection(False, str(error), None, None)
    result = project_fixed(pixel, fit)
    if result.valid and support.query(result.xy_m)[0] > 2.:
        return GroundProjection(False, "outside_sampled_driving_surface", None, None)
    return result


def _score_frame(key, meta, saved, label, sensors, fit, support):
    side = meta["camera_side"]
    obs = saved["vru_observation"]
    if obs["source_id"] != f"{WEIGHT_SHA}/{key}":
        raise ValueError("预测来源与冻结权重或图像帧不符")
    if saved["status"] not in ("ok", "empty") or saved["error"]:
        raise ValueError("存在未成功的封存推理帧")
    # 投影只接收实际大类检测框与固定地图资料，参考标签仅在下段配对评分。
    detections = []
    by_raw = {}
    for det in obs["detections"]:
        projection = _project_box(det["xyxy"], side, sensors, fit, support)
        detections.append(dict(key=key, role=side, raw_index=det["raw_index"],
                               class_id=det["class_id"], xyxy=det["xyxy"],
                               **asdict(projection)))
        by_raw[det["raw_index"]] = projection
    raw_gt = label["labels"]
    targets = [dict(xyxy=g["bbox_xyxy_visible_pixels"], class_id=g["category"]) for g in raw_gt]
    if [(r["xyxy"], r["class_id"]) for r in meta["gt"]] != [(r["xyxy"], r["class_id"]) for r in targets]:
        raise ValueError("N15 可见实例与 N17 索引标注不一致")
    mapped = map_predictions(saved["detections"], key)
    if [p.raw_index for p in mapped.kept] != list(by_raw):
        raise ValueError("映射与 N17 封存输出不一致")
    _, events = count_frame(targets, mapped)
    scores = []
    for event in events:
        idx = event["gt_index"]
        gt = raw_gt[idx]
        dist = gt["camera_distance_m"]
        if not np.isfinite(dist) or dist < 0.:
            raise ValueError("无效参考距离")
        prediction = by_raw.get(event["raw_index"])
        reference = _project_box(gt["bbox_xyxy_visible_pixels"], side, sensors, fit, support)
        error = None
        if prediction and prediction.valid and reference.valid:
            error = float(np.linalg.norm(np.subtract(prediction.xy_m, reference.xy_m)))
        scores.append(dict(key=key, role=side, track_id=gt["track_id"], class_id=gt["category"],
                           match_status=event["status"], raw_index=event["raw_index"],
                           range_bin="0_20m" if dist < 20. else "20_40m" if dist < 40. else "40m_plus",
                           distance_to_actor_origin_3d_m=dist, scale=meta["gt"][idx]["pixel_scale"],
                           occlusion=gt["occlusion_bin"], reference_xy_proxy_m=reference.xy_m,
                           predicted_xy_m=prediction.xy_m if prediction else None,
                           invalid_reference=reference.reason,
                           invalid_prediction=prediction.reason if prediction else "missed_detection",
                           proxy_error_m=error, absolute_actor_xy_error_m=None))
    return detections, scores


def _group_summary(rows):
    errors = [r["proxy_error_m"] for r in rows if r["proxy_error_m"] is not None]
    return dict(references=len(rows), matched=sum(r["raw_index"] is not None for r in rows),
                valid_proxy_pairs=len(errors), p95_proxy_error_m=float(np.quantile(errors, .95)) if errors else None,
                rmse_proxy_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                actor_xy_pairs=0, actor_xy_p95_m=None)


def _scene_frames(scene, scene_dir, metadata, saved, fit, support, processed):
    predictions, scores = [], []
    for capture in scene["frames"]:
        for view, frame in capture["views"].items():
            side = {"车端": "vehicle", "路侧": "roadside"}[view]
            key = f'carla_{scene["map"]}_{scene["scene_kind"]}_{side}_{capture["carla_frame_id"]}'
            if key in processed or frame["frame_id"] != capture["carla_frame_id"]:
                raise ValueError("重复或不一致的 CARLA 采集帧")
            processed.add(key)
            meta = metadata[key]
            if (meta["role"] != "model_val" or meta["original_n15_role"] != "model_val"
                    or meta["camera_side"] != side or meta["image_sha256"] != frame["rgb_sha256"]
                    or meta["timestamp_s"] != capture["source_time_s"]
                    or meta["namespace"]["episode_id"] != scene["episode_id"]):
                raise ValueError("采集序列、图像 SHA 或同帧时钟不一致")
            _verify(scene_dir / frame["rgb"], frame["rgb_sha256"])
            label_path = scene_dir / frame["label"]
            _verify(label_path, frame["label_sha256"])
            label = _read(label_path)
            if (label["frame_id"] != frame["frame_id"] or label["source_time_s"] != meta["timestamp_s"]
                    or label["rgb_sha256"] != frame["rgb_sha256"] or label["view"] != view):
                raise ValueError("可见性标签没有绑定同帧实际 RGB")
            detections, gt = _score_frame(key, meta, saved[key], label, scene["camera_calibration"], fit, support)
            predictions.extend(detections)
            scores.extend(gt)
    return predictions, scores


def run_carla_projection(dataset_root, development_root, output_dir):
    root, development, out = map(Path, (dataset_root, development_root, output_dir))
    out.mkdir(parents=True, exist_ok=True)
    capture_root = root / "artifacts/节点资料/N15_CARLA双视角标注与SPD审计/02_运行产物" / CAPTURE_RUN
    manifest_path = capture_root / "CARLA双视角数据清单.json"
    capture_manifest = _read(manifest_path)
    proof = _read(development / "baseline/seed_17_封存.json")
    pred_file = development / "baseline/seed_17/逐帧预测跟踪与计时.jsonl"
    meta_file = development / "验证数据元信息/逐帧数据索引.jsonl"
    if proof["weight_sha256"] != WEIGHT_SHA or proof["files"][pred_file.name] != PREDICTION_SHA:
        raise ValueError("N17 模型或预测文件身份错误")
    _verify(pred_file, PREDICTION_SHA)
    _verify(meta_file, METADATA_SHA)
    saved, metadata = _carla_rows(pred_file), _carla_rows(meta_file)
    if saved.keys() != metadata.keys() or len(saved) != 300:
        raise ValueError("N15/N17 开发域应为 300 个同帧双视角样本")
    map_path = root / "environments/carla_0.9.16_server/CarlaUE4/Content/Carla/Maps/OpenDrive/Town05_Opt.xodr"
    bridge = root / "environments/carla_bridge_py311" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    points_path = out / "已知道路静态采样点.npy"
    subprocess.run([str(bridge), "-I", "-B", str(Path(__file__).with_name("carla_map_samples.py")),
                    str(map_path), str(points_path)], check=True, timeout=120)
    points = np.load(points_path, allow_pickle=False)
    map_sha = sha256_file(map_path)
    processed, predictions, scores, scenes = set(), [], [], {}
    for group in capture_manifest["groups"]:
        if group["project_role"] != "model_val":
            continue
        if group["map"] != map_path.stem or group["status"] != "completed":
            raise ValueError("开发地图或采集状态错误")
        scene_dir = capture_root / "model_val" / group["map"] / group["scene_kind"]
        scene_path = scene_dir / "场景采集清单.json"
        _verify(scene_path, group["manifest_sha256"])
        scene = _read(scene_path)
        if scene["map_opendrive_sha256"] != map_sha:
            raise ValueError("OpenDRIVE 与 N15 采集地图不一致")
        try:
            fit, support, info = _fit_roadside(scene, points)
        except ValueError as error:
            fit = support = None
            info = dict(calibration_failure=str(error))
        scenes[group["scene_kind"]] = dict(manifest_sha256=group["manifest_sha256"], **info)
        detections, references = _scene_frames(scene, scene_dir, metadata, saved, fit, support, processed)
        predictions.extend(detections)
        scores.extend(references)
    if processed != set(metadata):
        raise ValueError("遗漏 N17 已登记 CARLA 帧")
    _write(out / "路侧地图标定与独立控制点.json", scenes)
    _write_rows(out / "逐预测投影及无效原因.jsonl", predictions)
    _write_rows(out / "逐目标可见接地点代理.jsonl", scores)
    bins = {name: _group_summary([r for r in scores if r["range_bin"] == name])
            for name in ("0_20m", "20_40m", "40m_plus")}
    strata = sorted({(r["role"], r["class_id"], r["range_bin"], r["scale"], r["occlusion"]) for r in scores})
    _write(out / "类别距离遮挡和尺度分层.json",
           [dict(role=role, class_id=cls, range_bin=dist, scale=scale, occlusion=occ,
                 **_group_summary([r for r in scores if (r["role"], r["class_id"], r["range_bin"],
                                                          r["scale"], r["occlusion"]) == (role, cls, dist, scale, occ)]))
            for role, cls, dist, scale, occ in strata])
    summary = dict(frames=len(processed), predictions=len(predictions),
                   valid_predictions=sum(r["valid"] for r in predictions), **_group_summary(scores),
                   reference_xy_pairs=0, bins=bins, invalid_predictions=dict(Counter(
                       r["reason"] for r in predictions if not r["valid"])), gate_passed=False,
                   n16_limits_p95_m={"0_20m": .5, "20_40m": 1.},
                   source=dict(weight_sha256=WEIGHT_SHA, prediction_sha256=PREDICTION_SHA,
                               metadata_sha256=METADATA_SHA, capture_manifest_sha256=sha256_file(manifest_path),
                               opendrive_sha256=map_sha, sampled_map_sha256=sha256_file(points_path)),
                   limitations=["车端外参仅在采集前记录一次，未保存逐帧采集时位姿。",
                                "实例可见框底部与检测框底部在同一局部地面上的距离是参考点代理。",
                                "冻结标签仅有相机至 actor 原点的三维距离，无逐帧独立 actor 地面 XY。",
                                "分层距离采用标注的三维相机距离；不可用的绝对定位门槛保留未评。"])
    _write(out / "CARLA开发图像地面投影复核.json", summary)
    return summary


def write_geometry_evidence(output_dir):
    """以生产投影和标定函数复算 L01～L04，保存原始输入、输出和拒绝原因。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    matrix, pixel = np.diag([.1, .1, 1.]), [50., 25.]
    ground = project_fixed(pixel, matrix)
    error = float(np.linalg.norm(np.subtract(ground.xy_m, [5., 2.5])))
    l01 = dict(matrix=matrix.tolist(), pixel=pixel, result=asdict(ground), error_m=error,
               passed=ground.valid and error <= 1e-8)

    controls = np.array([[0., 0.], [100., 0.], [100., 100.], [0., 100.], [30., 40.], [80., 70.]])
    checks = [[50., 25.], [60., 60.]]
    targets = [[5.3, 2.9], [6., 6.]]
    ground_points = controls * .1
    ground_points[-1] += [8., 4.]
    def fit(src, dst, min_inliers):
        return fit_homography(src, dst, validation_image_xy=checks, validation_ground_xy=targets,
                              min_inliers=min_inliers)
    model = fit(controls, ground_points, 4)
    line = [[0., 0.], [10., 20.], [20., 40.], [30., 60.]]
    rejected = {}
    for tag, src, dst, required in (("collinear", line, ground_points[:4], 4),
                                    ("insufficient", controls, ground_points, 6)):
        try:
            fit(src, dst, required)
        except ValueError as exc:
            rejected[tag] = str(exc)
    l02 = dict(image_xy=controls.tolist(), ground_xy=ground_points.tolist(), validation_image_xy=checks,
               validation_ground_xy=targets, collinear_image_xy=line, insufficient_min_inliers=6,
               inliers=model.inlier_mask.tolist(), H=model.matrix.tolist(),
               validation_errors_m=model.validation_errors_m.tolist(), rejected=rejected,
               passed=(rejected == {"collinear": "collinear_control_points",
                                    "insufficient": "insufficient_ransac_inliers"}
                       and bool(np.allclose(model.validation_errors_m, [.5, 0.], atol=1e-8))))

    center, plane = [0., 0., 10.], [0., 0., 1., 0.]
    rays = []
    for direction in ([0., 0., -1.], [1., 0., 0.], [0., 0., 1.]):
        try:
            point, reason = ray_ground_intersection(center, direction, plane), None
        except ValueError as exc:
            point, reason = None, str(exc)
        rays.append(dict(direction=direction, point_m=point, reason=reason))
    l03 = dict(center_m=center, ground_plane=plane, rays=rays,
               passed=(rays[0]["point_m"] == (0., 0., 0.) and
                       [r["reason"] for r in rays[1:]] == ["ray_parallel_to_ground", "ground_behind_camera"]))
    poses = {1.2: np.diag([1., -1., -1., 1.]), 1.5: np.diag([1., -1., -1., 1.])}
    for pose in poses.values():
        pose[2, 3] = 10.
    def projected(pose_time):
        return project_mobile([0., 0.], np.eye(3), poses[pose_time], plane,
                              capture_time_s=1.2, pose_time_s=pose_time)
    before = projected(1.2)
    poses[1.5][0, 3] = 20.
    after = projected(1.2)
    stale = projected(1.5)
    l04 = dict(capture_s=1.2, processing_s=1.5, pixel=[0., 0.], K=np.eye(3).tolist(),
               ground_plane=plane, poses={str(t): p.tolist() for t, p in poses.items()},
               original=asdict(before), future_changed=asdict(after), substituted_pose=asdict(stale),
               passed=(before.valid and before == after and stale.reason == "capture_pose_time_mismatch"))
    reports = dict(homography_cases=l01, calibration_report=l02, ray_cases=l03, pose_time_audit=l04)
    for name, report in reports.items():
        _write(out / (name + ".json"), report)
    return {name: report["passed"] for name, report in reports.items()}
