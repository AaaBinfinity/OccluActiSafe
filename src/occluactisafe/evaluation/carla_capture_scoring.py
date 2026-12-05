"""N18 补采。先用冻结权重处理两侧真实 RGB 并封存，随后独立读取足迹和可见标注评分。"""
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from occluactisafe.data.adapters.spd import sha256_file
from occluactisafe.evaluation.carla_projection import WEIGHT_SHA, _fit_roadside
from occluactisafe.evaluation.detection_metrics import _match
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.detector_vru import broad_class, observe_detections
from occluactisafe.experiments.resolution_trial import CLASSES, ForwardBudget
from occluactisafe.perception.adapters.ultralytics import UltralyticsDetector
from occluactisafe.perception.calibration import carla_camera_to_project
from occluactisafe.perception.nms_backend import locked_nms_backend
from occluactisafe.perception.projection import GroundProjection, project_fixed, project_mobile
from occluactisafe.perception.tracker import ByteTrack
from occluactisafe.perception.types import Detection, Detections, TrackNamespace
from occluactisafe.perception.video_fusion import project_frame


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _checked_rgb(online, row):
    path = online / row["rgb"]
    if path.parent != online or sha256_file(path) != row["rgb_sha256"]:
        raise ValueError("帧路径或 RGB 指纹不符")
    with Image.open(path) as im:
        if im.size != (row["width"], row["height"]):
            raise ValueError("相机原图分辨率不符")
        return np.asarray(im.convert("RGB"))


def _models(scene, frames, controls):
    if (controls.ndim != 2 or controls.shape[1] != 3 or len(controls) < 12
            or not np.isfinite(controls).all()):
        raise ValueError("局部道路控制点不足")
    roadside = [r for r in frames if r["side"] == "路侧"]
    fixed = roadside[0]
    if any(not np.allclose(r["camera_to_carla_world"], fixed["camera_to_carla_world"],
                           atol=1e-6, rtol=0.) or r["K"] != fixed["K"] for r in roadside):
        raise ValueError("路侧采集期间位置或内参发生变化")
    static = dict(camera_calibration={"路侧":fixed}, roadside_camera_fixed_world_pose={"attached_to_vehicle":False})
    model, support, checks = _fit_roadside(static, controls)
    # 仅根据静态路段采样拟合局部平面。每五点留一个并独立报告相对地图高程残差。
    ordered = np.unique(controls, axis=0)
    train = np.arange(len(ordered)) % 5 != 0
    design = np.column_stack((ordered[:, :2], np.ones(len(ordered))))
    coeffs, _, rank, _ = np.linalg.lstsq(design[train], ordered[train, 2], rcond=None)
    if rank != 3:
        raise ValueError("道路几何没有二维支撑")
    ground_plane = [float(-coeffs[0]), float(-coeffs[1]), 1., float(-coeffs[2])]
    differences = design[~train] @ coeffs - ordered[~train, 2]
    audit = dict(scene=scene, roadside=checks, vehicle_plane=ground_plane,
                 vehicle_plane_holdout_count=len(differences), vehicle_plane_holdout_delta_z_m=differences.tolist(),
                 vehicle_plane_p95_abs_z_m=float(np.quantile(abs(differences),.95)),
                 known_surface_support_radius_m=2., pixel_sigma_px=1., ground_sigma_m=.5)
    return model, support, ground_plane, cKDTree(ordered[train, :2]), audit


def _projector(row, models):
    model, roadside_support, plane, mobile_support, _ = models
    if row["source"] != "carla.SensorData.transform":
        raise ValueError("需要相机 SensorData 提供的采集位姿")
    pose = carla_camera_to_project(row["camera_to_carla_world"])
    def project(uv):
        if row["side"] == "路侧":
            measurement = project_fixed(uv, model)
            support = roadside_support
        else:
            measurement = project_mobile(uv, row["K"], pose, plane, capture_time_s=row["capture_s"],
                                         pose_time_s=row["capture_s"])
            support = mobile_support
        if measurement.valid and support.query(measurement.xy_m)[0] > 2.:
            return GroundProjection(False, "outside_sampled_driving_surface", None, None)
        return measurement
    return project


def _prepare(capture):
    manifest = read(capture/"开发地图补采清单.json")
    if manifest["status"] != "completed" or manifest["map"] != "Town05_Opt" or manifest["role"] != "model_val":
        raise ValueError("需要已完整封存的 Town05_Opt 开发采集")
    work, calibration, provenance = [], {}, {}
    for scene in manifest["scenes"]:
        name = scene["scene"]
        online = capture/name/"观测输入"
        index = online/"同步RGB与采集位姿.json"
        surface = online/"本地道路静态标定点.json"
        frames = read(index)
        if (Counter(r["side"] for r in frames) != {"车端":8, "路侧":8} or
                len({(r["side"], r["frame"]) for r in frames}) != 16):
            raise ValueError("每场预登记八个双视角采集帧")
        for fid in {r["frame"] for r in frames}:
            if len({r["capture_s"] for r in frames if r["frame"] == fid}) != 1:
                raise ValueError("双侧相机时钟或同步帧不符")
        motion = {}
        for side, expected, tolerance in (("车端",.35,.03),("路侧",0.,.001)):
            by_frame = sorted((r for r in frames if r["side"] == side), key=lambda r:r["frame"])
            positions = np.array([np.asarray(r["camera_to_carla_world"])[:3,3] for r in by_frame])
            step = np.linalg.norm(np.diff(positions,axis=0),axis=1)
            if not np.allclose(step,expected,rtol=0.,atol=tolerance):
                raise ValueError(f"{side}实际采集位姿不满足已登记的逐帧运动范围")
            motion[side] = dict(step_lengths_m=step.tolist(),
                                end_to_end_m=float(np.linalg.norm(positions[-1]-positions[0])))
        controls = np.asarray(read(surface), dtype=float)
        model = _models(name, frames, controls)
        calibration[name] = dict(model[-1],sensor_motion=motion)
        provenance[name] = dict(index_sha256=sha256_file(index), static_map_points_sha256=sha256_file(surface))
        for row in sorted(frames, key=lambda r:(r["frame"], r["side"])):
            work.append((scene, online, row, model))
    if len(work) != 32 or len(calibration) != 2:
        raise ValueError("补采协议为两场共32帧")
    return work, calibration, provenance


def infer_capture(capture, output, dataset_root):
    capture, output, dataset_root = map(Path, (capture, output, dataset_root))
    output.mkdir(parents=True, exist_ok=False)
    work, calibration, inputs = _prepare(capture)
    write(output/"采集帧与静态标定冻结.json", dict(calibrations=calibration, inputs=inputs,
          capture_manifest_sha256=sha256_file(capture/"开发地图补采清单.json")))
    n17 = dataset_root/"artifacts/节点资料/N17_检测器比较"
    weight = n17/"01_最终结果/last_n17_site_20261205_round01_yolov8x_seed17/YOLOv8x/seed_17/训练/weights/best.pt"
    if sha256_file(weight) != WEIGHT_SHA:
        raise ValueError("冻结模型指纹不符")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(output/"框架配置"))
    import torch
    from ultralytics import YOLO, __version__
    if not torch.cuda.is_available():
        raise RuntimeError("补采复核要求 CUDA")
    torch.cuda.set_device(0)
    tracks = {}
    trace = output/"实时检测与像素轨迹投影.jsonl"
    with execution_lock(n17/".gpu_0.lock"), locked_nms_backend("torchvision") as nms:
        model = YOLO(str(weight))
        detector = UltralyticsDetector(model, class_map=dict(enumerate(CLASSES)), confidence=.01,
                                       imgsz=1280, device="0", predict_kwargs=dict(
                                           classes=list(range(len(CLASSES))), quantize=32, iou=.7, max_det=300, nms=True))
        guard = ForwardBudget(1280, output/"实际模型前向计数.json", scored_frames=len(work))
        try:
            guard.attach(model, CLASSES, __version__)
            def predict(rgb, row, namespace, phase):
                guard.begin(phase)
                packet, raw = detector.detect_for_scoring(rgb, frame_id=str(row["frame"]),
                    timestamp_s=row["capture_s"], namespace=namespace)
                if packet.status == "error":
                    raise RuntimeError(packet.error_message)
                guard.finish()
                return raw, observe_detections(raw)
            _, first_dir, first, _ = work[0]
            first_image = _checked_rgb(first_dir, first)
            for _ in range(20):
                predict(first_image, first, TrackNamespace("vehicle","车端","开发预热"), "warmup")
            guard.end_warmup()
            with trace.open("w", encoding="utf-8") as stream:
                for scene, online, row, models in work:
                    image = _checked_rgb(online, row)
                    side = {"车端":"vehicle", "路侧":"roadside"}[row["side"]]
                    episode = scene["episode_id"]
                    namespace = TrackNamespace(side, row["side"], episode)
                    task = (episode, side)
                    if task not in tracks:
                        tracks[task] = ByteTrack()
                    torch.cuda.synchronize()
                    start = perf_counter()
                    raw, obs = predict(image, row, namespace, "model_val")
                    torch.cuda.synchronize()
                    after_detector = perf_counter()
                    kept = tuple(Detection(tuple(d["xyxy"]),d["score"],d["class_id"])
                                 for d in obs["detections"] if d["xyxy"][0]<d["xyxy"][2] and d["xyxy"][1]<d["xyxy"][3])
                    measured = Detections(str(row["frame"]),row["capture_s"],row["width"],row["height"],
                                          namespace,kept,"ok" if kept else "empty")
                    current = tracks[task].track(measured, row["capture_s"])
                    _, projected = project_frame(current, namespace=namespace, frame_id=row["frame"],
                        capture_s=row["capture_s"], width=row["width"], height=row["height"],
                        usable_s=row["capture_s"]+(perf_counter()-start), clock_domain=episode, map_id="Town05_Opt",
                        coordinate_frame_id="carla-project", projector=_projector(row,models))
                    result = dict(scene=scene["scene"], side=row["side"], frame=row["frame"], capture_s=row["capture_s"],
                                  original_rgb_path=str(online/row["rgb"]), rgb_sha256=row["rgb_sha256"],
                                  camera_xy_m=carla_camera_to_project(row["camera_to_carla_world"])[:2,3].tolist(),
                                  detections=[asdict(item) for item in raw], broad_observation=obs, tracks=projected,
                                  detector_ms=(after_detector-start)*1000., pipeline_ms=(perf_counter()-start)*1000.)
                    stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+"\n")
                    stream.flush()
            guard.verify_complete()
            if nms["postprocess_calls"] != len(work)+20:
                raise ValueError("实际 NMS 调用分母错误")
        finally:
            guard.close()
    environment = dict(gpu=torch.cuda.get_device_name(0), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                       torch=torch.__version__, cuda=torch.version.cuda, ultralytics=__version__, python=sys.version)
    receipt = dict(status="completed", weight_sha256=WEIGHT_SHA, weight_path=str(weight), capture_run=capture.name,
                   frames=len(work), model_val=guard.counts["model_val"], warmup=guard.counts["warmup"],
                   training_steps=0, environment=environment, nms=nms, prediction_sha256=sha256_file(trace),
                   source_commit=subprocess.check_output(["git","rev-parse","HEAD"],
                              cwd=Path(__file__).resolve().parents[3],text=True).strip(),
                   source_module_sha256=sha256_file(Path(__file__)),
                   calibration_sha256=sha256_file(output/"采集帧与静态标定冻结.json"))
    write(output/"推理封存.json",receipt)
    return receipt


def _score_one(pred, truth):
    if ((pred["frame"], pred["side"]) != (truth["frame"], truth["side"]) or
            abs(pred["capture_s"] - truth["capture_s"]) > 1e-6):
        raise ValueError("采集真值未与曝光帧对齐")
    refs = truth["labels"]
    candidates = [t for t in pred["tracks"] if t["reason"] != "not_current_confirmed_measurement"]
    pairs, _, unmatched = _match(
        [SimpleNamespace(xyxy=g["bbox_xyxy_visible_pixels"], class_id=broad_class(g["category"])) for g in refs],
        [SimpleNamespace(xyxy=t["xyxy"], class_id=t["category"]) for t in candidates], .5)
    matched = {int(i):candidates[int(j)] for i,j in pairs}
    scores = []
    for i, label in enumerate(refs):
        footprint = truth["footprints"][str(label["actor_id"])]
        corners = np.asarray(footprint["corners_project_xyz_m"], dtype=float)
        center = np.asarray(footprint["center_project_xyz_m"], dtype=float)
        if (corners.shape != (4,3) or center.shape != (3,) or not np.isfinite(corners).all()
                or not np.allclose(center, corners.mean(axis=0), atol=1e-6, rtol=0.)):
            raise ValueError("离线独立足迹无效")
        distance = float(np.linalg.norm(center[:2]-pred["camera_xy_m"]))
        tracked = matched.get(i)
        xy = tracked["xy_m"] if tracked and tracked["valid"] else None
        error = float(np.linalg.norm(center[:2]-xy)) if xy is not None else None
        box = label["bbox_xyxy_visible_pixels"]
        edge = max(box[2]-box[0], box[3]-box[1])
        scores.append(dict(scene=pred["scene"], side=pred["side"], frame=pred["frame"],
                           capture_s=pred["capture_s"], actor_id=label["actor_id"], fine_class=label["category"],
                           broad_class=broad_class(label["category"]), gt_box=box, footprint_xyz_m=corners.tolist(),
                           reference_xy_m=center[:2].tolist(), projected_xy_m=xy, actor_center_error_m=error,
                           distance_m=distance, range_bin="0_20m" if distance < 20 else "20_40m" if distance < 40 else "40m_plus",
                           scale="≤32 px" if edge <= 32 else "32–96 px" if edge <= 96 else ">96 px",
                           occlusion=label.get("occlusion_bin","unknown"), track_id=tracked["track_id"] if tracked else None,
                           reason=tracked["reason"] if tracked else "no_matching_current_track"))
    return scores, len(unmatched)


def _stats(rows):
    errors = [r["actor_center_error_m"] for r in rows if r["actor_center_error_m"] is not None]
    return dict(references=len(rows), matched=sum(r["track_id"] is not None for r in rows), valid_pairs=len(errors),
                p95_m=float(np.quantile(errors,.95)) if errors else None,
                rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None)


def score_capture(capture, output):
    capture, output = map(Path, (capture, output))
    receipt = read(output/"推理封存.json")
    trace = output/"实时检测与像素轨迹投影.jsonl"
    if (receipt["weight_sha256"] != WEIGHT_SHA or receipt["capture_run"] != capture.name or
            receipt["prediction_sha256"] != sha256_file(trace) or receipt["status"] != "completed"):
        raise ValueError("缺少与此采集一致的完整在线推理封存")
    frozen = output/"采集帧与静态标定冻结.json"
    if (receipt["calibration_sha256"] != sha256_file(frozen) or
            read(frozen)["capture_manifest_sha256"] != sha256_file(capture/"开发地图补采清单.json")):
        raise ValueError("补采或标定封存已更改")
    scoring, hidden, extra, hashes, seen = [], [], 0, {}, set()
    truth_by_key = {}
    for scene in read(capture/"开发地图补采清单.json")["scenes"]:
        name = scene["scene"]
        truth_path = capture/name/"离线真值/独立逐帧足迹与可见像素.json"
        hashes[str(truth_path)] = sha256_file(truth_path)
        for row in read(truth_path):
            key = (name, row["side"], row["frame"])
            mask_path = truth_path.parent / row["instance"]
            if key in truth_by_key or mask_path.parent != truth_path.parent or sha256_file(mask_path) != row["instance_sha256"]:
                raise ValueError("离线实例图或帧标识不符")
            truth_by_key[key] = row
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            pred = json.loads(line)
            key = (pred["scene"], pred["side"], pred["frame"])
            if key in seen:
                raise ValueError("重复在线帧")
            seen.add(key)
            truth = truth_by_key[key]
            scores, fp = _score_one(pred, truth)
            extra += fp
            scoring.extend(scores)
            if truth["hidden"]:
                hidden.append(dict(scene=key[0],side=key[1],frame=key[2],hidden=truth["hidden"]))
    if seen != truth_by_key.keys() or len(seen) != receipt["frames"]:
        raise ValueError("独立参考或推理分母不完整")
    write(output/"独立足迹逐目标定位误差.json",scoring)
    write(output/"实例掩码完全不可见目标.json",hidden)
    by_bin = {}
    for name, threshold in (("0_20m",.5), ("20_40m",1.)):
        summary = _stats([r for r in scoring if r["range_bin"] == name])
        summary.update(limit_m=threshold, passed=summary["p95_m"] is not None and summary["p95_m"] <= threshold)
        by_bin[name] = summary
    strata = sorted({(r["side"],r["range_bin"],r["fine_class"],r["scale"],r["occlusion"]) for r in scoring})
    grouped = [dict(side=k[0],range_bin=k[1],fine_class=k[2],scale=k[3],occlusion=k[4],
                    **_stats([r for r in scoring if
                    (r["side"],r["range_bin"],r["fine_class"],r["scale"],r["occlusion"]) == k])) for k in strata]
    report = dict(frames=len(seen), weight_sha256=WEIGHT_SHA, **_stats(scoring), bins=by_bin,
                  gate_passed=all(v["passed"] for v in by_bin.values()), by_stratum=grouped,
                  unmatched_current_tracks=extra, hidden_actor_view_frames=sum(len(r["hidden"]) for r in hidden),
                  invalid_reason_counts=dict(Counter(r["reason"] for r in scoring if r["reason"])),
                  truth_sources_sha256=hashes, prediction_sha256=receipt["prediction_sha256"],
                  reference="CARLA 同帧 snapshot actor 的有向包围盒底面四角中心，单位 m；按相机水平距离分层。",
                  scope="Town05_Opt 两处开发条件、静止车辆及行人、移动本车与固定路侧；误差仅对有效配对。",
                  detected_reference="框底中心与局部地面交点，车辆朝向及外形可能导致相对底面中心的系统偏差。")
    write(output/"真实补采双视角定位评测.json",report)
    return report


def draw_capture(output):
    from .projection_figures import _overlay_figure
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    configure_plot_fonts()
    output = Path(output)
    folder = output/"补采中文图集"
    folder.mkdir(exist_ok=True)
    score_path = output/"独立足迹逐目标定位误差.json"
    trace_path = output/"实时检测与像素轨迹投影.jsonl"
    scores = read(score_path)
    frames = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    sources = {str(p):sha256_file(p) for p in (trace_path, score_path)}
    figures = []
    def save(fig, name, details):
        try:
            for ext in ("png","svg"):
                path = folder/(name+"."+ext)
                fig.savefig(path,dpi=175,metadata={"Date":None} if ext == "svg" else None)
                figures.append(dict(file=path.name,sha256=sha256_file(path),**details))
        finally:
            plt.close(fig)
    with plt.rc_context({"svg.hashsalt":"n18-capture", "path.simplify":False}):
        fig, axes = plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
        for i,(band,gate) in enumerate((("0_20m",.5),("20_40m",1.))):
            for j,side in enumerate(("车端","路侧")):
                ax=axes[i,j]
                for cls,label,color in (("vehicle","车辆","#195b89"),("pedestrian","行人","#c15c22")):
                    group = [r for r in scores if (r["range_bin"],r["side"],r["fine_class"]) == (band,side,cls)]
                    vals = sorted(r["actor_center_error_m"] for r in group if r["actor_center_error_m"] is not None)
                    if vals:
                        ax.step([vals[0],*vals],np.arange(len(vals)+1)/len(vals),where="post",
                                color=color,label=f"{label} {len(vals)}/{len(group)}")
                    else:
                        ax.plot([],[],color=color,label=f"{label} 0/{len(group)}")
                ax.axvline(gate,linestyle=":",color="gray",label="N16 p95 上限")
                ax.set(title=("0–20 m" if i == 0 else "20–40 m")+"  ·  "+side,
                       xlabel="与同帧足迹底面中心的误差 / m",ylabel="累计比例",ylim=(-.02,1.05))
                ax.legend(fontsize=8)
                ax.grid(alpha=.2)
        fig.suptitle("Town05 实采独立足迹定位误差   |   图例为有效配对 / 全部可见参考框")
        save(fig,"真实双视角对独立足迹的误差分布",dict(source=str(score_path),visible_references=len(scores)))
        for scene in sorted({f["scene"] for f in frames}):
            for side in ("车端","路侧"):
                all_frames = [r for r in frames if (r["scene"],r["side"])==(scene,side)]
                chosen = next((r for r in all_frames if any(t["valid"] for t in r["tracks"])),all_frames[0])
                refs = [r for r in scores if (r["scene"],r["side"],r["frame"])==(scene,side,chosen["frame"])]
                path = Path(chosen["original_rgb_path"])
                if sha256_file(path) != chosen["rgb_sha256"]:
                    raise ValueError("绘图 RGB 与提交推理数据不符")
                sources[str(path)] = chosen["rgb_sha256"]
                meta = dict(key=f'{scene} / 帧 {chosen["frame"]}', camera_side="vehicle" if side=="车端" else "roadside",
                            domain="CARLA 补采", timestamp_s=chosen["capture_s"],gt=[dict(xyxy=r["gt_box"]) for r in refs])
                save(_overlay_figure(meta,chosen["tracks"],path),scene+side+"现场图像与投影框",
                     dict(source=str(path), rgb_sha256=chosen["rgb_sha256"],frame=chosen["frame"],capture_s=chosen["capture_s"]))
    write(folder/"图表来源与哈希.json",dict(files=figures,source_sha256=sources))
    return len(figures)
