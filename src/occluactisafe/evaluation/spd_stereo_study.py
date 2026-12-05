"""V3 拟合分区的双视角、移动地面对照。在线输出封存后按物理序列顺序评分。"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from occluactisafe.data.adapters.spd import resolve_index_path
from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE, SPDGeometry
from occluactisafe.evaluation.carla_center_study import SPLIT
from occluactisafe.evaluation.projection_metrics import (
    BANDS, WEIGHT_SHA, dump, file_sha, json_line, location_summary, pair_references, records,
    score_published_frame, select_current_tracks,
)
from occluactisafe.perception.projection import bottom_contact, project_mobile
from occluactisafe.perception.spd_stereo import StereoView, color_signature, local_ground_plane, pair_views
from occluactisafe.perception.types import TrackNamespace
from occluactisafe.perception.vehicle_center import BoxView, estimate_center


ARMS = ("baseline","local_plane","stereo","stereo_cuboid")


def fit_calibration(geometry, split):
    """静态三角点、车载高度和类别尺寸均限制在选择折。"""
    sites, groups = {}, {}
    for site, value in split["sites"].items():
        seqs = sorted(value["fit_episodes"])
        sites[site] = {**value,"fit_episodes":seqs[:-1],"dev_episodes":[seqs[-1],*value["dev_episodes"]]}
        for episode in seqs:
            groups[episode.rsplit("-",1)[1]] = (site,"heldout_fit" if episode == seqs[-1] else "fit_selection")
    audit = geometry.fit_road_planes({**split,"sites":sites})
    heights = []
    for site,value in audit.items():
        for p in value["pairs"]:
            if p.get("split") != "fit":
                continue
            seq,fid = p["sequence"],p["first"]
            camera,_ = geometry.capture_pose(seq,fid)
            _,_,nominal,lidar = geometry.camera(VEHICLE,seq,fid)
            lidar_at_capture = camera @ np.linalg.solve(nominal,lidar)
            z = np.linalg.solve(lidar_at_capture,[*p["world_xyz_m"],1.])[2]
            heights.append(dict(site=site,seq=seq,frame=fid,height_m=float(-z)))
    if not heights:
        raise ValueError("没有实图可辨识的车载离地高度")
    height = float(np.median([r["height_m"] for r in heights]))
    tracks = defaultdict(list)
    for key in split["train_keys"]:
        if not key.startswith("spd_infrastructure-side_"):
            continue
        _,side,seq,fid = key.split("_")
        if groups[seq][1] != "fit_selection":
            continue
        path = geometry.base/side/geometry.rows[side,seq,fid]["label_camera_std_path"]
        for row in geometry.document(path):
            if row["type"] in ("Car","Van","Truck","Bus"):
                tracks[row["type"],seq,row["track_id"]].append([row["3d_dimensions"][k] for k in "lwh"])
    templates = []
    for cls in ("Car","Van","Truck","Bus"):
        by_track = [np.median(values,axis=0) for key,values in tracks.items() if key[0]==cls]
        if by_track:
            templates.append(dict(id=cls+"-P50",lwh_m=np.median(by_track,axis=0).tolist(),tracks=len(by_track)))
    return groups, dict(planes=audit,vehicle_lidar_height_m=height,height_inputs=heights,templates=templates)


def lane_tangents(geometry, site):
    lane_map = geometry.document(geometry.base/"maps"/f"{site}.json")["LANE"]
    segments = []
    for lane in lane_map.values():
        if lane["lane_type"] != "CITY_DRIVING":
            continue
        xy = np.array([list(map(float,point.strip("()").split(","))) for point in lane["centerline"]])
        delta = np.diff(xy,axis=0)
        length = np.linalg.norm(delta,axis=1)
        good = length > 1e-3
        segments.extend(np.column_stack(((xy[:-1]+xy[1:])[good]*.5,delta[good]/length[good,None])))
    return np.asarray(segments)


def _observations(g, row, site, height_m):
    side,seq,fid = row["side"],row["sequence_id"],row["frame_id"]
    original = g.rows[side,seq,fid]
    timestamp = int(original["image_timestamp"])/1e6
    if timestamp != row["timestamp_s"]:
        raise ValueError("RGB回放时刻与官方索引不符")
    path,_ = resolve_index_path(g.root,side,original["image_path"],kind="image")
    if file_sha(path) != row["rgb_sha256"]:
        raise ValueError("外观裁片与冻结GPU输入不一致")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    ns = TrackNamespace("vehicle" if side==VEHICLE else "roadside",side,f"{site}-{seq}")
    raw_frame = row["tracks"][0]["frame_id"] if row["tracks"] else fid
    current,dropped = select_current_tracks(row,ns,raw_frame,timestamp)
    recorded_size = row["width"],row["height"]
    if recorded_size != (rgb.shape[1],rgb.shape[0]):
        raise ValueError("双视角模型原图尺寸不符")
    mapper,provenance = g.projector(site,side,seq,fid,*recorded_size)
    k,_,pose,lidar = g.camera(side,seq,fid)
    local = None
    view = StereoView(k,pose,timestamp)
    if side == VEHICLE:
        try:
            camera,_ = g.capture_pose(seq,fid)
            view = StereoView(k,camera,timestamp)
            local = local_ground_plane(camera @ np.linalg.solve(pose,lidar),height_m)
        except ValueError:
            view = None
    observations = []
    for t in current:
        base = dict(track_id=t.track_id,category=t.class_id,xyxy=list(t.xyxy),score=t.score,
                    xy_m=None,valid=False,reason=None,contact_uv=None,local_xy_m=None,
                    covariance_m2=None,local_covariance_m2=None)
        try:
            uv = bottom_contact(t.xyxy,*recorded_size)
        except ValueError as exc:
            base.update(reason=str(exc),hist=None)
            observations.append(base)
            continue
        projected = mapper(uv)
        base.update(contact_uv=uv,valid=projected.valid,reason=projected.reason,xy_m=projected.xy_m,
                    covariance_m2=projected.covariance_m2,hist=color_signature(rgb,t.xyxy))
        if local is not None:
            position = project_mobile(uv,k,view.camera_to_world,local,capture_time_s=timestamp,pose_time_s=timestamp)
            if position.valid:
                base.update(local_xy_m=position.xy_m,local_covariance_m2=position.covariance_m2)
        observations.append(base)
    return view,observations,dropped,provenance


def estimate_pair(g, pair, calibration, site, lanes):
    left,right = pair[VEHICLE],pair[ROADSIDE]
    views, observations, dropped, provenance = {},{},{},{}
    for row in (left,right):
        side = row["side"]
        views[side],observations[side],dropped[side],provenance[side] = _observations(
            g,row,site,calibration["vehicle_lidar_height_m"])
    pairs, counts = ([],dict(pair_rejected="missing_capture_pose"))
    if all(v is not None for v in views.values()):
        pairs,counts = pair_views(views[VEHICLE],views[ROADSIDE],observations[VEHICLE],observations[ROADSIDE])
    for entry in pairs:
        tracks = observations[VEHICLE][entry["left"]],observations[ROADSIDE][entry["right"]]
        center = entry["xyz_m"][:2]
        center_obb = center
        if tracks[0]["category"] == "vehicle" and site in g.planes and len(lanes):
            boxes = [BoxView(tuple(t["xyxy"]),np.linalg.inv(views[side].camera_to_world),views[side].intrinsics)
                     for t,side in zip(tracks,(VEHICLE,ROADSIDE))]
            result = estimate_center(boxes,center,g.planes[site],lanes,calibration["templates"])
            entry["cuboid"] = result
            if result["valid"]:
                center_obb = result["xy_m"]
        for t in tracks:
            t.update(stereo_xy_m=center,stereo_cuboid_xy_m=center_obb)
    for tracks in observations.values():
        for track in tracks:
            track.pop("hist")
    return dict(pair_id=left["pair_id"],group=left["group"],site=site,seq=left["sequence_id"],
                frames={side:row["frame_id"] for side,row in pair.items()},
                timestamps={side:row["timestamp_s"] for side,row in pair.items()},
                sizes={side:[row["width"],row["height"]] for side,row in pair.items()},
                pairs=pairs,counts=counts,observations=observations,dropped=dropped,geometry_inputs=provenance)


def _arm_rows(tracks, arm):
    key = {"baseline":"xy_m","local_plane":"local_xy_m","stereo":"stereo_xy_m",
           "stereo_cuboid":"stereo_cuboid_xy_m"}[arm]
    return [dict(t,xy_m=t[key],valid=True,reason=None) if t.get(key) is not None else t for t in tracks]


def _score_fold(g, path, fold, arms, result_path):
    metrics, associations = defaultdict(list),Counter()
    with result_path.open("w",encoding="utf-8") as stream:
        for row in records(path):
            if row["group"] != fold:
                continue
            seq = row["seq"]
            per_side = {}
            for side in (VEHICLE,ROADSIDE):
                fid = row["frames"][side]
                label_file = g.rows[side,seq,fid]["label_camera_std_path"]
                labels = g.document(g.base/side/label_file)
                per_side[side] = {}
                for arm in arms:
                    predicted = _arm_rows(row["observations"][side],arm)
                    refs,extras,others = score_published_frame(g,side,seq,fid,labels,predicted,*row["sizes"][side])
                    per_side[side][arm] = refs
                    metrics[arm].extend(dict(side=side,**{k:r[k] for k in ("fine_class","occlusion","track_id",
                                                    "distance_band","error_m","reason")}) for r in refs)
                    json_line(stream,dict(pair_id=row["pair_id"],side=side,arm=arm,refs=refs,extras=extras,
                                          unsupported=others))
            pair = dict(vehicle_sequence=seq,vehicle_frame=row["frames"][VEHICLE],
                        infrastructure_frame=row["frames"][ROADSIDE])
            coop = g.document(g.base/"cooperative"/"label"/(pair["vehicle_frame"]+".json"))
            paired,ambiguous = pair_references(coop,per_side[VEHICLE]["baseline"],per_side[ROADSIDE]["baseline"],
                                               pair=pair,vehicle_time=row["timestamps"][VEHICLE],
                                               roadside_time=row["timestamps"][ROADSIDE])
            gt = {key:{r[f"{key}_track_id"]:r["target_id"] for r in paired if r[f"{key}_track_id"] is not None}
                  for key in ("vehicle","roadside")}
            associations["reference_target_frames"] += len(paired)
            associations["ambiguous_reference"] += len(ambiguous)
            for r in paired:
                ids=(bool(r["vehicle_track_id"]),bool(r["roadside_track_id"]))
                associations[{(False,False):"neither",(True,False):"vehicle_only",(False,True):"roadside_only",
                              (True,True):"both_visible"}[ids]] += 1
            for p in row["pairs"]:
                v,r = (gt[key].get(tid) for tid,key in zip(p["track_ids"],("vehicle","roadside")))
                outcome = "unscored_pair" if v is None or r is None else "correct_pair" if v==r else "wrong_pair"
                associations[outcome] += 1
                json_line(stream,dict(pair_id=row["pair_id"],source_track_ids=p["track_ids"],physical_ids=[v,r],
                                      association_outcome=outcome))
    return dict(arms={arm:location_summary(metrics[arm]) for arm in arms},associations=dict(associations))


def _worst_relative(arm):
    values = [arm["by_distance"][name]["p95_m"] for name in BANDS]
    return max(value/threshold for value,threshold in zip(values,BANDS.values())) if None not in values else None


def save_comparison_figure(out, results):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts
    configure_plot_fonts()
    names = dict(baseline="框底单应性/射线",local_plane="车端局部平面",stereo="双视角三角化",
                 stereo_cuboid="双视角立体盒")
    fig,axes = plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for row,(key,fold) in enumerate((("fit","选择序列"),("fold_check","整段留出序列"))):
        for col,(band,limit) in enumerate(BANDS.items()):
            ax = axes[row,col]
            labels = list(results[key]["arms"])
            statistics = [results[key]["arms"][arm]["by_distance"][band] for arm in labels]
            bars = ax.bar(range(len(labels)),[s["p95_m"] or 0. for s in statistics],
                          color=["#43759d","#50836b","#bd8238","#8674a3"][:len(labels)])
            for bar,s in zip(bars,statistics):
                ax.annotate(f'{s["p95_m"]:.2f} m\nn={s["valid_count"]}' if s["p95_m"] is not None else "无有效观测",
                            (bar.get_x()+bar.get_width()/2,bar.get_height()),ha="center",va="bottom",fontsize=8)
            ax.set_ylim(0,max(limit,*[s["p95_m"] or 0 for s in statistics])*1.35)
            ax.set_xticks(range(len(labels)),[names[a] for a in labels])
            ax.axhline(limit,color="#ac342f",ls="--",label=f"冻结上限 {limit:g} m")
            ax.set_title(f"{fold} · {band.replace('_','–')} m"); ax.set_ylabel("水平误差 p95（m）")
            ax.legend(loc="upper right")
    fig.suptitle("真实 SPD 拟合分区 · 车辆及弱势交通参与者定位误差")
    paths = []
    for suffix in ("png","svg"):
        path = out/f"双视角与移动地面定位误差.{suffix}"
        fig.savefig(path,dpi=150)
        paths.append(dict(file=path.name,sha256=file_sha(path)))
    plt.close(fig)
    dump(out/"定位图来源与哈希.json",dict(source="双目开发对照结果.json",source_sha256=file_sha(out/"双目开发对照结果.json"),
                                       files=paths))


def run(dataset, input_dir, output_parent):
    node = dataset/"artifacts"/"节点资料"/"N17_检测器比较"
    split_path = node/"02_运行产物"/"n17_site_20261205"/"partition"/"split.json"
    if file_sha(split_path) != SPLIT:
        raise ValueError("V3划分指纹不符")
    split = json.loads(split_path.read_bytes())
    source = input_dir/"拟合集双侧RGB推理.jsonl"
    receipt = json.loads((input_dir/"双侧RGB推理收尾.json").read_bytes())
    if (receipt["status"] != "completed" or receipt["result"]["weight_sha256"] != WEIGHT_SHA
            or receipt["result"]["ledger_sha256"] != file_sha(source)):
        raise ValueError("拟合推理记录或权重与封存收尾不一致")
    groups_by_pair = defaultdict(dict)
    seen = set()
    fit = set(split["train_keys"])
    for row in records(source):
        if row["key"] not in fit or row["key"] in seen or row["side"] in groups_by_pair[row["pair_id"]]:
            raise ValueError("双端拟合任务含未登记/重复键")
        seen.add(row["key"])
        groups_by_pair[row["pair_id"]][row["side"]] = row
    if not groups_by_pair or len(seen)>368 or len(seen)!=2*len(groups_by_pair):
        raise ValueError("双端拟合任务预算或配对不完整")
    out = output_parent/f"n18_spd_stereo_{uuid4().hex}"
    out.mkdir(parents=True,exist_ok=False)
    geometry = SPDGeometry(dataset/"V2X-Seq-SPD")
    folds,calibration = fit_calibration(geometry,split)
    dump(out/"物理分区及静态先验.json",dict(groups=folds,**calibration))
    lanes = {site:lane_tangents(geometry,site) for site in split["sites"]}
    online = out/"各源量测与双目对应冻结.jsonl"
    with online.open("w",encoding="utf-8") as stream:
        for pair in groups_by_pair.values():
            left,right = pair[VEHICLE],pair[ROADSIDE]
            seq = left["sequence_id"]
            site,fold = folds[seq]
            if (right["sequence_id"] != seq or left["group"] != fold or right["group"] != fold):
                raise ValueError("成对物理序列或分区错误")
            json_line(stream,estimate_pair(geometry,pair,calibration,site,lanes[site]))
    before = file_sha(online)
    train = _score_fold(geometry,online,"fit_selection",ARMS,out/"选择折逐框评分及关联原值.jsonl")
    baseline = train["arms"]["baseline"]["by_distance"]
    eligible = {name:_worst_relative(value) for name,value in train["arms"].items()
                if name!="baseline" and _worst_relative(value) is not None
                and all(value["by_distance"][b]["valid_count"]>=baseline[b]["valid_count"] for b in BANDS)}
    if not eligible:
        raise ValueError("选择区无带有效分母的候选")
    chosen = min(eligible,key=eligible.get)
    dump(out/"查看留出标签前的选择冻结.json",dict(selected=chosen,relative_worst=eligible,fit=train,
                                                   prediction_sha256=before))
    check = _score_fold(geometry,online,"heldout_fit",("baseline",chosen),out/"整段留出逐框评分及关联原值.jsonl")
    fixed,control = check["arms"][chosen],check["arms"]["baseline"]
    passed = (fixed["frozen_distance_gates_pass"] and
        all(fixed["by_distance"][b]["valid_count"]>=control["by_distance"][b]["valid_count"] for b in BANDS)
        and (chosen=="local_plane" or check["associations"].get("wrong_pair",0)==0))
    if file_sha(online)!=before:
        raise ValueError("冻结后在线结果发生改变")
    results = dict(run_id=out.name,selected=chosen,recommend_formal_validation=passed,fold_check=check,
                   fit=train,input_sha256=file_sha(source),rgb_frames=len(seen),pairs=len(groups_by_pair),
                   weight_sha256=WEIGHT_SHA,split_sha256=SPLIT,online_sha256=before,
                   limitation="原始点云和真实到达时刻不可得；实图关联由近同步源级回放核查，不作外场已送达结论。")
    dump(out/"数据来源与哈希.json",geometry.digests)
    dump(out/"双目开发对照结果.json",results)
    save_comparison_figure(out,results)
    return out,results


def main(argv=None):
    dataset = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
    review = dataset/"artifacts"/"节点资料"/"N18_相机标定与视频融合"/"04_开发与复核"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--dataset",type=Path,default=dataset)
    parser.add_argument("--output-parent",type=Path,default=review)
    args = parser.parse_args(argv)
    if args.input is None:
        found = sorted(review.glob("n18_spd_stereo_input_*/拟合集双侧RGB推理.jsonl"))
        if len(found)!=1:
            raise ValueError("需要一个完整且唯一的双侧RGB拟合包，请用 --input 明确选择")
        args.input = found[0].parent
    out,results = run(args.dataset,args.input,args.output_parent)
    print(out)
    print(results["selected"], results["recommend_formal_validation"])


if __name__ == "__main__":
    main()
