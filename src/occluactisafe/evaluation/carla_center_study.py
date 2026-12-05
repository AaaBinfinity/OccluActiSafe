"""N18 独立场景的中心估计；先封存 RGB 推理和单/双视角中心，再开启足迹评分。"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from occluactisafe.data.adapters.spd import sha256_file
from occluactisafe.evaluation.carla_capture_scoring import read, write, _stats
from occluactisafe.perception.calibration import carla_camera_to_project
from occluactisafe.perception.vehicle_center import BoxView, estimate_center


SPLIT = "c54497f364789bfa5140deb0ca404d54b316ac64e92f551a5c7239cb40fa9d03"


def class_priors(dataset_root):
    root = Path(dataset_root)
    split_path = root/"artifacts/节点资料/N17_检测器比较/01_最终结果/last_n17_site_20261205/partition/split.json"
    if sha256_file(split_path) != SPLIT:
        raise ValueError("训练序列划分与冻结身份不符")
    folder = root/"V2X-Seq-SPD/V2X-Seq-SPD/infrastructure-side"
    info_path = folder/"data_info.json"
    mapping = {(r["sequence_id"],r["frame_id"]):r for r in read(info_path)}
    groups = defaultdict(list)
    sources = {}
    for key in read(split_path)["train_keys"]:
        if not key.startswith("spd_infrastructure-side_"):
            continue
        _, _, seq, frame = key.split("_")
        path = folder/mapping[seq,frame]["label_camera_std_path"]
        raw = path.read_bytes()
        sources[key] = hashlib.sha256(raw).hexdigest()
        for row in json.loads(raw):
            cls = row["type"]
            if cls not in ("Car","Van","Truck","Bus") or not str(row["track_id"]).strip():
                continue
            shape = [float(row["3d_dimensions"][k]) for k in ("l","w","h")]
            if not all(np.isfinite(shape)) or min(shape) <= 0.:
                raise ValueError("训练维度样本无效")
            groups[seq,cls,row["track_id"]].append(shape)
    templates, counts = [], {}
    for cls in ("Car","Van","Truck","Bus"):
        shapes = [np.median(samples,axis=0) for key,samples in groups.items() if key[1] == cls]
        counts[cls] = len(shapes)
        if not shapes:
            continue
        for q in (10,50,90):
            templates.append(dict(id=f"{cls}-p{q}",lwh_m=np.percentile(shapes,q,axis=0).tolist()))
    if counts["Car"] == 0:
        raise ValueError("没有训练折乘用车尺寸先验")
    return dict(templates=templates, track_counts=counts, source_frames=len(sources),
                split_sha256=SPLIT, data_info_sha256=sha256_file(info_path), training_sources_sha256=sources)


def _fallback(track):
    return dict(valid=track["valid"],xy_m=track["xy_m"],covariance_m2=track["covariance_m2"],
                reason=track["reason"],reference_point="broad_vru_ground_contact_as_center",
                method="broad_vru_visible_contact_approximation")


def _estimate(views, tracks, plane, lanes, priors, support):
    origins = np.asarray([t["xy_m"] for t in tracks])
    if tracks[0]["category"] == "vehicle":
        value = estimate_center(views, origins.mean(axis=0), plane, lanes, priors["templates"])
    elif len(tracks) == 1:
        value = _fallback(tracks[0])
    else:
        value = _fallback(tracks[0])
        delta = origins-origins.mean(axis=0)
        # 同步双端误差可能相关，保留原协方差均值并添加两端分歧。
        value.update(xy_m=origins.mean(axis=0).tolist(), covariance_m2=(
            np.mean([t["covariance_m2"] for t in tracks],axis=0)+delta.T@delta/len(tracks)).tolist())
    if value["valid"] and support.query(value["xy_m"])[0] > 2.:
        value.update(valid=False,reason="center_outside_known_surface",xy_m=None,covariance_m2=None)
    return value


def _pairs(left, right):
    if not left or not right:
        return []
    costs = np.full((len(left),len(right)), 1e6)
    for i,a in enumerate(left):
        for j,b in enumerate(right):
            if a["category"] == b["category"]:
                dist = np.linalg.norm(np.subtract(a["xy_m"],b["xy_m"]))
                if dist <= 5.:
                    costs[i,j] = dist
    rows, cols = linear_sum_assignment(costs)
    return [(int(i),int(j),float(costs[i,j])) for i,j in zip(rows,cols) if costs[i,j] < 1e6]


def estimate_run(capture, output, prior_path):
    capture, output, prior_path = map(Path,(capture,output,prior_path))
    priors = read(prior_path)
    pred_path = output/"实时检测与像素轨迹投影.jsonl"
    receipt = read(output/"推理封存.json")
    if sha256_file(pred_path) != receipt["prediction_sha256"] or receipt["capture_run"] != capture.name:
        raise ValueError("冻结推理与补采身份不一致")
    frozen = read(output/"采集帧与静态标定冻结.json")
    if sha256_file(output/"采集帧与静态标定冻结.json") != receipt["calibration_sha256"]:
        raise ValueError("原始补采几何已更改")
    geometry = {}
    for name, cfg in frozen["calibrations"].items():
        online = capture/name/"观测输入"
        index, points = online/"同步RGB与采集位姿.json", online/"本地道路静态标定点.json"
        lanes = online/"本地静态车道方向.json"
        if (sha256_file(index) != frozen["inputs"][name]["index_sha256"] or
                sha256_file(points) != frozen["inputs"][name]["static_map_points_sha256"]):
            raise ValueError("在线地图几何与输入封存不符")
        directions = read(lanes)
        if directions["coordinate_frame"] != "project-right-handed":
            raise ValueError("车道切向与项目坐标系不一致")
        geometry[name] = dict(frames={(r["side"],r["frame"]):r for r in read(index)},
                              support=cKDTree(np.asarray(read(points))[:,:2]),
                              plane=np.asarray(cfg["vehicle_plane"]), lanes=np.asarray(directions["road_waypoints"]),
                              lanes_sha256=sha256_file(lanes))
    frame_groups = defaultdict(dict)
    for line in pred_path.read_text("utf-8").splitlines():
        frame = json.loads(line)
        frame_groups[frame["scene"],frame["frame"]][frame["side"]] = frame
    saved = []
    for (scene,fid), both in frame_groups.items():
        geo = geometry[scene]
        tracks, camera = {}, {}
        for side in ("车端","路侧"):
            row = both[side]
            meta = geo["frames"][side,fid]
            pose = np.linalg.inv(carla_camera_to_project(meta["camera_to_carla_world"]))
            camera[side] = (pose,np.asarray(meta["K"]))
            tracks[side] = [t for t in row["tracks"] if t["valid"]]
        mono = []
        for side in ("车端","路侧"):
            for t in tracks[side]:
                start = perf_counter()
                value = _estimate([BoxView(tuple(t["xyxy"]),*camera[side])],[t],geo["plane"],geo["lanes"],
                                  priors,geo["support"])
                mono.append(dict(side=side,track_id=t["track_id"],category=t["category"],
                                 inputs_available_s=t["source_available_s"],fit_ms=(perf_counter()-start)*1000.,**value))
        joint = []
        for i,j,dist in _pairs(tracks["车端"],tracks["路侧"]):
            left,right = tracks["车端"][i],tracks["路侧"][j]
            views = [BoxView(tuple(t["xyxy"]),*camera[s]) for s,t in (("车端",left),("路侧",right))]
            start = perf_counter()
            value = _estimate(views,[left,right],geo["plane"],geo["lanes"],priors,geo["support"])
            joint.append(dict(vehicle_id=left["track_id"],roadside_id=right["track_id"],category=left["category"],
                              contact_distance_m=dist,inputs_available_s=max(left["source_available_s"],
                              right["source_available_s"]),fit_ms=(perf_counter()-start)*1000.,**value))
        saved.append(dict(scene=scene,frame=fid,capture_s=both["车端"]["capture_s"],
                          mono=mono,joint=joint))
    path = output/"独立批中心估计与候选原值.json"
    write(path,saved)
    proof = dict(prediction_sha256=receipt["prediction_sha256"],prior_sha256=sha256_file(prior_path),
                 center_predictions_sha256=sha256_file(path),lane_sources={k:v["lanes_sha256"] for k,v in geometry.items()},
                 valid_single=sum(t["valid"] for f in saved for t in f["mono"]),
                 valid_joint=sum(t["valid"] for f in saved for t in f["joint"]),synchronized_ticks=len(saved))
    write(output/"独立批中心估计封存.json",proof)
    return proof


def _measured(ref, value, mode):
    xy = value["xy_m"] if value and value["valid"] else None
    distance = None if xy is None else float(np.linalg.norm(np.subtract(xy,ref["reference_xy_m"])))
    row = dict(ref)
    row.update(mode=mode,center_xy_m=xy,actor_center_error_m=distance,
               reason=value["reason"] if value else (ref["reason"] or "no_center_estimate"),
               template=value.get("selected",{}).get("template") if value else None)
    return row


def _by_band(rows):
    bands = {}
    for key,limit in (("0_20m",.5),("20_40m",1.)):
        summary = _stats([r for r in rows if r["range_bin"] == key])
        bands[key] = dict(summary,limit_m=limit,passed=summary["p95_m"] is not None and summary["p95_m"] <= limit)
    return dict(totals=_stats(rows),bins=bands,passed=all(r["passed"] for r in bands.values()))


def score_centers(output):
    output = Path(output)
    base_path = output/"独立足迹逐目标定位误差.json"
    est_path = output/"独立批中心估计与候选原值.json"
    proof = read(output/"独立批中心估计封存.json")
    if sha256_file(est_path) != proof["center_predictions_sha256"]:
        raise ValueError("中心估计未封存或被改动")
    refs = read(base_path)
    by_track = {(r["scene"],r["frame"],r["side"],r["track_id"]):r["actor_id"] for r in refs
                if r["track_id"] is not None}
    mono, joints, errors = {}, {}, []
    for frame in read(est_path):
        for value in frame["mono"]:
            mono[frame["scene"],frame["frame"],value["side"],value["track_id"]] = value
        for item in frame["joint"]:
            a = by_track.get((frame["scene"],frame["frame"],"车端",item["vehicle_id"]))
            b = by_track.get((frame["scene"],frame["frame"],"路侧",item["roadside_id"]))
            if a is None or b is None or a != b:
                errors.append(dict(scene=frame["scene"],frame=frame["frame"],vehicle_actor=a,roadside_actor=b))
                continue
            key = (frame["scene"],frame["frame"],a)
            if key in joints:
                raise ValueError("同帧独立参考一对多")
            joints[key] = item
    scored = []
    by_actor = defaultdict(list)
    for r in refs:
        by_actor[r["scene"],r["frame"],r["actor_id"]].append(r)
        item = mono.get((r["scene"],r["frame"],r["side"],r["track_id"]))
        scored.append(_measured(r,item,"单目"))
    cooperative = []
    for key, sides in by_actor.items():
        # 分层优先使用车端参考距离；同物理目标在一帧只进入一次。
        ref = next((r for r in sides if r["side"] == "车端"), sides[0])
        paired = joints.get(key)
        record = _measured(ref,paired,"双源共同配对")
        record["track_id"] = [paired["vehicle_id"],paired["roadside_id"]] if paired else None
        cooperative.append(record)
    buckets = defaultdict(list)
    for r in [*scored,*cooperative]:
        buckets[r["mode"],r["side"] if r["mode"]=="单目" else "双源",r["range_bin"],r["fine_class"],
                r["scale"],r["occlusion"]].append(r)
    write(output/"中心估计逐目标独立评分.json",dict(monocular=scored,joint=cooperative,
          incorrect_or_unmatched_joint=errors))
    result = dict(baseline_contact=_by_band(refs), single_view=_by_band(scored), two_view=_by_band(cooperative),
                  single_by_side={s:_by_band([r for r in scored if r["side"] == s]) for s in ("车端","路侧")},
                  association_errors=len(errors),center_predictions_sha256=proof["center_predictions_sha256"],
                  base_reference_sha256=sha256_file(base_path), strata=[dict(mode=k[0],side=k[1],range_bin=k[2],
                  fine_class=k[3],scale=k[4],occlusion=k[5],**_stats(v)) for k,v in sorted(buckets.items())],
                  limits="双源配对以物理目标-时刻去重。两源收到的同步输入用于离线估计，未实测车载网络传送和控制实时性。")
    write(output/"中心估计与原始接地点独立开发结果.json",result)
    return result


def draw_centers(output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts
    configure_plot_fonts()
    output = Path(output)
    base = output/"独立足迹逐目标定位误差.json"
    scored = output/"中心估计逐目标独立评分.json"
    values = read(scored)
    variants = [("原始接地点",read(base)),("单目中心",values["monocular"]),("联合中心",values["joint"])]
    folder = output/"中心估计中文图集"
    folder.mkdir(exist_ok=True)
    files = []
    with plt.rc_context({"svg.hashsalt":"n18-center-1","path.simplify":False}):
        fig, axes = plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
        for i,(band,limit) in enumerate((("0_20m",.5),("20_40m",1.))):
            for j,(cls,title) in enumerate((("vehicle","车辆"),("pedestrian","行人"))):
                ax = axes[i,j]
                for mode,rows in variants:
                    all_rows = [r for r in rows if r["range_bin"] == band and r["fine_class"] == cls]
                    errors = sorted(r["actor_center_error_m"] for r in all_rows if r["actor_center_error_m"] is not None)
                    label = f"{mode} {len(errors)}/{len(all_rows)}"
                    if errors:
                        ax.step([errors[0],*errors],np.arange(len(errors)+1)/len(errors),where="post",label=label)
                    else:
                        ax.plot([],[],label=label)
                ax.axvline(limit,color="gray",ls=":",label="N16 p95 上限")
                ax.set(title=("0–20 m" if i==0 else "20–40 m")+" · "+title,
                       xlabel="与真实底面中心的水平误差 / m",ylabel="累计比例",ylim=(-.02,1.05))
                ax.legend(fontsize=8)
                ax.grid(alpha=.2)
        fig.suptitle("新路段独立批：地面中心与框底接地点   |   图例为有效定位对数 / 参考分母")
        try:
            for ext in ("png","svg"):
                file = folder/("独立路段逐类中心误差分布."+ext)
                fig.savefig(file,dpi=180,metadata={"Date":None} if ext=="svg" else None)
                files.append(dict(name=file.name,sha256=sha256_file(file)))
        finally:
            plt.close(fig)
    write(folder/"图表来源与哈希.json",dict(files=files,sources={str(p):sha256_file(p) for p in (base,scored)}))
