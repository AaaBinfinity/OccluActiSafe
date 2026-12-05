"""在指定 19 条 SPD 选择序列标定单目尺度，冻结真实检测输出后逐侧复核四条整段留出。"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np

from occluactisafe.data.adapters.spd import normalize_visible_box
from occluactisafe.data.spd_lidar_inputs import SPLIT_SHA
from occluactisafe.data.spd_perception import CLASS_MAP
from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE, SPDGeometry
from occluactisafe.evaluation.projection_metrics import (
    BANDS, COARSE, WEIGHT_SHA, dump, file_sha, json_line, location_summary, records, score_published_frame,
)
from occluactisafe.evaluation.spd_surface_study import BASE_SHA
from occluactisafe.perception.monocular_depth import (
    FEATURES, PARAMETERS, TARGETS, decode_center, encode_target, fit_forest, measure, tree_progress,
)


META_SHA = "f64774cc6c1cd71b1e4726b71e9b64485b5ff69e41edf0ae2bfc81eb0a02c171"
SIDES = (VEHICLE, ROADSIDE)


def split_groups(config):
    groups = {}
    for site, item in config["sites"].items():
        episodes = sorted(item["fit_episodes"])
        for episode in episodes:
            seq = episode.rsplit("-",1)[1]
            if seq in groups or episode in item["dev_episodes"]:
                raise ValueError("physical_sequence_leakage")
            groups[seq] = (site,"heldout_fit" if episode == episodes[-1] else "fit_selection")
    return groups


def pose_for_frame(g, side, seq, fid):
    k, _, official_camera, lidar = g.camera(side,seq,fid)
    if side == VEHICLE:
        try:
            pose, support = g.capture_pose(seq,fid)
        except ValueError as exc:
            return k, None, official_camera, lidar, [], str(exc)
    else:
        pose, support = official_camera, []
    return k, pose, official_camera, lidar, support, None


def samples_for_fit(g, split, groups, meta_path, out):
    active = sorted(key for key in split["train_keys"] if key.startswith("spd_")
                    and groups[key.split("_")[2]][1] == "fit_selection")
    if not active or set(active) & set(split["dev_keys"]) or len(active) != len(set(active)):
        raise ValueError("fit_partition_not_disjoint")
    need = set(active)
    sizes = {r["key"]:(r["width"],r["height"]) for r in records(meta_path) if r["key"] in need}
    if sizes.keys() != need:
        raise ValueError("missing_authoritative_image_dimensions")
    x, y = defaultdict(list), defaultdict(list)
    stats = defaultdict(Counter)
    with (out/"选择序列逐标签拟合行号.jsonl").open("w", encoding="utf-8") as stream:
        for key in active:
            _, side, seq, fid = key.split("_")
            site,_ = groups[seq]
            k, pose, official_camera, lidar, support, pose_error = pose_for_frame(g,side,seq,fid)
            optical_from_lidar = np.linalg.solve(official_camera,lidar)
            frame = g.rows[side,seq,fid]
            path = g.base/side/frame["label_camera_std_path"]
            results = []
            for item in g.document(path):
                entry = dict(token=item["token"],track_id=item["track_id"],raw_class=item["type"])
                results.append(entry)
                category = COARSE.get(CLASS_MAP.get(item["type"]))
                try:
                    if category is None:
                        raise ValueError("out_of_scope_class")
                    if pose is None:
                        raise ValueError(pose_error)
                    box = normalize_visible_box(item,*sizes[key])["visible_box"]
                    xyxy = [box[name] for name in ("xmin","ymin","xmax","ymax")]
                    measurement = measure(xyxy,sizes[key],category,site,k,pose)
                    center, height = item["3d_location"], item["3d_dimensions"]["h"]
                    bottom = [center["x"],center["y"],center["z"]-height/2,1.]
                    target = encode_target(measurement,k,(optical_from_lidar @ bottom)[:3])
                except ValueError as exc:
                    entry["reason"] = str(exc)
                    stats[side][str(exc)] += 1
                    continue
                entry.update(array_index=len(x[side]),coarse_class=category)
                x[side].append(measurement.features)
                y[side].append(target)
                stats[side]["included"] += 1
            json_line(stream,dict(key=key,side=side,site=site,sequence=seq,frame=fid,size=sizes[key],
                                  image_us=int(frame["image_timestamp"]),lidar_us=int(frame["pointcloud_timestamp"]),
                                  relative_label=frame["label_camera_std_path"],
                                  label_sha256=g.digests[path.relative_to(g.root).as_posix()],
                                  pose_support=support,labels=results))
    matrices = {side:(np.array(x[side],np.float32),np.array(y[side],np.float64)) for side in SIDES}
    arrays = {side+"_"+name:m for side, pair in matrices.items() for name,m in zip(("features","targets"),pair)}
    np.savez_compressed(out/"选择序列特征与监督原值.npz",**arrays)
    return matrices, {side:dict(v) for side,v in stats.items()}, len(active)


def frozen_predictions(g, base, groups, models, path):
    counts = defaultdict(Counter)
    folds = Counter()
    seen = set()
    with path.open("w", encoding="utf-8") as stream:
        for pair in records(base):
            site, seq, group = pair["site"],pair["seq"],pair["group"]
            if groups[seq] != (site,group):
                raise ValueError("replay_group_mismatch")
            for side in SIDES:
                fid = pair["frames"][side]
                key = f"spd_{side}_{seq}_{fid}"
                if key in seen:
                    raise ValueError("duplicate_frame")
                seen.add(key)
                folds[group] += 1
                k, pose, _, _, support, failure = pose_for_frame(g,side,seq,fid)
                tracks = []
                ready = []
                for observation in pair["observations"][side]:
                    track = dict(observation)
                    tracks.append(track)
                    try:
                        box = measure(track["xyxy"],pair["sizes"][side],track["category"],site,k,pose)
                    except ValueError as exc:
                        track["monocular_reason"] = failure or str(exc)
                        counts[group][track["monocular_reason"]] += 1
                        continue
                    ready.append((track,box))
                if ready:
                    predicted = models[side].predict(np.stack([b.features for _,b in ready]))
                    for (track,box), estimate in zip(ready,predicted,strict=True):
                        try:
                            center = decode_center(box,k,pose,estimate)
                        except ValueError as exc:
                            track["monocular_reason"] = str(exc)
                            counts[group][str(exc)] += 1
                            continue
                        track.update(monocular=center, regression_targets=estimate.tolist())
                        counts[group]["regressed"] += 1
                raw = g.rows[side,seq,fid]
                json_line(stream,dict(key=key,seq=seq,site=site,group=group,side=side,frame=fid,
                                      size=pair["sizes"][side],image_us=int(raw["image_timestamp"]),
                                      lidar_us=int(raw["pointcloud_timestamp"]),pose_support=support,tracks=tracks))
    if folds != {"fit_selection":304,"heldout_fit":64}:
        raise ValueError("unexpected_real_rgb_denominator")
    return dict(counts), dict(folds)


def score(g, online, fold, output):
    refs_by_arm = defaultdict(list)
    with output.open("w",encoding="utf-8") as stream:
        for row in records(online):
            if row["group"] != fold:
                continue
            side,seq,fid = row["side"],row["seq"],row["frame"]
            label_path = g.base/side/g.rows[side,seq,fid]["label_camera_std_path"]
            labels = g.document(label_path)
            for arm in ("baseline","monocular"):
                preds = row["tracks"]
                if arm == "monocular":
                    preds = [dict(t,xy_m=t["monocular"]["xy_m"],valid=True,reason=None)
                             if "monocular" in t else t for t in preds]
                refs, extras, other = score_published_frame(g,side,seq,fid,labels,preds,*row["size"])
                refs_by_arm[arm].extend(dict(r,side=side) for r in refs)
                json_line(stream,dict(key=row["key"],side=side,arm=arm,references=refs,extras=extras,
                                      out_of_scope=other))
    return {arm:location_summary(refs) for arm,refs in refs_by_arm.items()}


def figures(out, result, diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts

    configure_plot_fonts()
    assets = []
    def save(fig, name):
        for ext in ("png","svg"):
            p = out/(name+"."+ext)
            fig.savefig(p,dpi=160)
            assets.append(dict(path=p.name,sha256=file_sha(p)))
        plt.close(fig)

    fig,axes = plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for index,title in enumerate(("光学深度尺度对数","横向偏移／框宽","纵向偏移／框高")):
        ax = axes[index]
        for side,name in ((VEHICLE,"车端"),(ROADSIDE,"路侧")):
            rows = diagnostics[side]["tree_progress"]
            ax.plot([r["trees"] for r in rows],[r["rmse"][index] for r in rows],
                    label=f'{name} · {rows[0]["sample_count"]} 个拟合样本')
        ax.set_title(title)
        ax.set_xlabel("累计回归树数")
        ax.set_ylabel("拟合子集均方根误差")
        ax.legend(fontsize=8)
    save(fig,"逐树集合拟合误差原值")

    fig,axes = plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for i,(fold,name) in enumerate((("fit","选择序列"),("heldout","整段留出"))):
        for j,(band,limit) in enumerate(BANDS.items()):
            ax = axes[i,j]
            stats = [result[fold][arm]["by_distance"][band] for arm in ("baseline","monocular")]
            ax.bar([0,1],[r["p95_m"] or 0 for r in stats],color=["#5a7183","#39745e"])
            for x,r in enumerate(stats):
                label = f'{r["p95_m"]:.2f} m' if r["valid_count"] else "无有效"
                ax.text(x,r["p95_m"] or 0,f'{label}\n{r["valid_count"]}/{r["reference_count"]}',
                        va="bottom",ha="center")
            ax.set_ylim(0,max(limit,*[r["p95_m"] or 0 for r in stats])*1.34)
            ax.axhline(limit,ls="--",color="#aa4743",label=f"冻结上限 {limit:g} m")
            ax.set_xticks([0,1],["原基线","单目回归"])
            ax.set_ylabel("水平误差 p95（m）")
            ax.set_title(name+" · "+band.replace("_","–")+" m")
            ax.legend()
    save(fig,"单目回归定位误差与有效参考数")
    dump(out/"单目图表来源与哈希.json",dict(sources={name:file_sha(out/name) for name in (
        "冻结单目深度开发对照结果.json","逐树拟合诊断与模型哈希.json")},assets=assets))


def run(dataset, baseline, output_parent):
    import joblib
    import sklearn

    site_root = dataset/"artifacts/节点资料/N17_检测器比较/01_最终结果/last_n17_site_20261205"
    split_path = site_root/"partition/split.json"
    meta_path = site_root/"round01_yolov8x/seed_17/冻结数据元信息/逐帧数据索引.jsonl"
    base = baseline/"各源量测与双目对应冻结.jsonl"
    inputs = {p.name:file_sha(p) for p in (split_path,meta_path,base)}
    if list(inputs.values()) != [SPLIT_SHA,META_SHA,BASE_SHA]:
        raise ValueError("frozen_split_metadata_or_predictions_changed")
    root = Path(__file__).resolve().parents[3]
    code = subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    from occluactisafe.perception import monocular_depth
    code_files = [Path(__file__),Path(monocular_depth.__file__)]
    out = output_parent/f"n18_spd_monocular_{uuid4().hex}"
    out.mkdir(parents=True,exist_ok=False)
    config = json.loads(split_path.read_bytes())
    groups = split_groups(config)
    if Counter(fold for _,fold in groups.values()) != {"fit_selection":19,"heldout_fit":4}:
        raise ValueError("unexpected_fit_physical_sequence_count")
    dump(out/"单目拟合计划与版本.json",dict(code_commit=code,source_sha256={p.name:file_sha(p) for p in code_files},
         input_sha256=inputs,groups=groups,features=FEATURES,targets=TARGETS,parameters=PARAMETERS,
         python=sys.version,sklearn_version=sklearn.__version__,numpy_version=np.__version__,
         frozen_yolo_weight_sha256=WEIGHT_SHA,training_device="CPU",new_yolo_forwards=0))
    g = SPDGeometry(dataset/"V2X-Seq-SPD")
    x_y,counts,frames = samples_for_fit(g,config,groups,meta_path,out)
    models, diagnostics = {}, {}
    for side,(x,y) in x_y.items():
        t0 = perf_counter()
        model = fit_forest(x,y)
        elapsed = perf_counter()-t0
        model_path = out/(side+"_极端随机树标定.joblib")
        joblib.dump(model, model_path, compress=3)
        models[side] = model
        sample,progress = tree_progress(model,x,y)
        diagnostics[side] = dict(model=model_path.name,model_sha256=file_sha(model_path),fit_time_s=elapsed,
             samples=len(x),source_counts=counts[side],diagnostic_sample_indices=sample.tolist(),tree_progress=progress)
    dump(out/"逐树拟合诊断与模型哈希.json",diagnostics)
    online = out/"真实检测单目输出冻结.jsonl"
    usage,folds = frozen_predictions(g,base,groups,models,online)
    fingerprint = file_sha(online)
    dump(out/"查看评测标签前冻结.json",dict(online_sha256=fingerprint,models={s:d["model_sha256"] for s,d in
         diagnostics.items()},counts=usage,folds=folds,fit_frames=frames,fit_label_counts=counts))
    fit = score(g,online,"fit_selection",out/"选择折逐目标原值.jsonl")
    held = score(g,online,"heldout_fit",out/"整段留出逐目标原值.jsonl")
    passed = bool(held["monocular"]["frozen_distance_gates_pass"] and all(
        held["monocular"]["by_distance"][band]["valid_count"] >= held["baseline"]["by_distance"][band]["valid_count"]
        for band in BANDS))
    if file_sha(online) != fingerprint:
        raise ValueError("scoring_changed_online_output")
    result = dict(run_id=out.name,code_commit=code,fit=fit,heldout=held,usage=usage,all_frames=folds,
         training_frames=frames,training_labels=counts,recommend_formal_validation=passed,online_sha256=fingerprint)
    dump(out/"冻结单目深度开发对照结果.json",result)
    dump(out/"实际读取标定与标签哈希.json",g.digests)
    figures(out,result,diagnostics)
    dump(out/"单目标定产物清单.json",dict(files=[dict(file=p.name,bytes=p.stat().st_size,sha256=file_sha(p))
                                          for p in sorted(out.iterdir()) if p.is_file()]))
    return out,result


def main(argv=None):
    dataset = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--dataset",type=Path,default=dataset)
    args.add_argument("--baseline",type=Path)
    args.add_argument("--output-parent",type=Path)
    options = args.parse_args(argv)
    review = options.dataset/"artifacts/节点资料/N18_相机标定与视频融合/04_开发与复核"
    path, result = run(options.dataset,options.baseline or review/"n18_spd_stereo_3e670bf386404998ac4b7225527d2b0b",
                       options.output_parent or review)
    print(path,result["recommend_formal_validation"])


if __name__ == "__main__":
    main()
