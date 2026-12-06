"""从 N15 冻结的训练和模型验证组核对真实时钟、静态地图及 CARLA 四秒监督资格。"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from occluactisafe.prediction.evaluate import sha256, write_json


DATA = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
NODES = DATA/"artifacts/节点资料"
N15 = NODES/"N15_CARLA双视角标注与SPD审计/02_运行产物/n15_carla_b27b994ed8a74239ae3d4ac7ff484af6"
FROZEN = "b452318fdfd5803273bae7f61dd66a6ab8d90ca0b2c89fdcf395229fc3b98b15"
ROLES = ("train","model_val")
VIEWS = ("车端","路侧")


def coverage(times):
    """锚点和所需时刻均始于本物理段的独立 10 Hz 网格，真实点允许 10 µs 浮点差。"""
    times=np.asarray(times,dtype=np.float64)
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError("段内真实采集时刻须有限且严格递增")
    local=times-times[0]
    grid=np.rint(local*10).astype(int)
    present=set(grid[np.abs(local-grid*.1)<=1e-5].tolist())
    return [dict(tenth=t,history=all(t-k in present for k in range(20)),
                 future=all(t+k in present for k in range(1,41))) for t in sorted(present)]


def contained(base,relative):
    if Path(relative).is_absolute():
        raise ValueError("组内文件须使用相对路径")
    path=(base/relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("组内来源越界")
    return path


def inspect_scene(root, maps, row):
    role=row["project_role"]
    if role not in ROLES:
        raise ValueError("仅允许读取 CARLA train 和 model_val 原始场景")
    directory=contained(root/role,Path(row["map"])/row["scene_kind"])
    manifest=contained(directory,"场景采集清单.json")
    if sha256(manifest)!=row["manifest_sha256"]:
        raise ValueError("冻结场景清单 SHA 不符")
    scene=json.loads(manifest.read_bytes())
    for key in ("group_id","project_role","map","scene_kind","episode_id"):
        if scene[key]!=row[key]:
            raise ValueError(f"场景与总清单的 {key} 不符")
    map_file=contained(maps,scene["map"]+".xodr")
    if sha256(map_file)!=scene["map_opendrive_sha256"]:
        raise ValueError("本机 OpenDRIVE 地图实物与采集地图身份不符")
    actors={r["track_id"]:r["category"] for r in scene["actor_catalog"]}
    if len(actors)!=len(scene["actor_catalog"]):
        raise ValueError("场景物理轨迹 ID 重复")
    source_fields={k:set() for k in ("per_frame","view_index","visible_label","hidden_review","actor_catalog","label_record")}
    sources={"rgb_sha256":0,"instance_sha256":0,"label_sha256":0}
    file_types=Counter(p.suffix.lower() for p in directory.iterdir() if p.is_file())
    labels, visible_by_frame=Counter(),{}
    for actor in scene["actor_catalog"]:
        source_fields["actor_catalog"].update(actor)
    times=[];ids=[]
    for frame in scene["frames"]:
        source_fields["per_frame"].update(frame)
        fid,t=frame["carla_frame_id"],frame["source_time_s"]
        times.append(t);ids.append(fid)
        if set(frame["views"])!=set(VIEWS):
            raise ValueError("缺同步视角")
        seen=set()
        for view in VIEWS:
            ref=frame["views"][view]
            source_fields["view_index"].update(ref)
            label_path=contained(directory,ref["label"])
            if sha256(label_path)!=ref["label_sha256"]:
                raise ValueError("离线可见标注 SHA 不符")
            data=json.loads(label_path.read_bytes())
            if (ref["frame_id"],data["frame_id"],data["source_time_s"],data["view"])!=(fid,fid,t,view):
                raise ValueError("图像与标注时钟不匹配")
            source_fields["label_record"].update(data)
            for tag,k,record_sha in (("rgb","rgb","rgb_sha256"),("instance","mask","instance_sha256")):
                path=contained(directory,ref[k])
                if not path.is_file() or ref[k+"_sha256"]!=data[record_sha]:
                    raise ValueError("RGB/实例掩码引用或登记 SHA 不匹配")
                # 对实际文件重算，证明当前硬盘上的可读输入与源端登记相同。
                if sha256(path)!=data[record_sha]:
                    raise ValueError(f"{tag} 实物 SHA 不符")
                sources[record_sha]+=1
            sources["label_sha256"]+=1
            for item in data["labels"]:
                source_fields["visible_label"].update(item)
                if item["track_id"] not in actors:
                    raise ValueError("可见标注无法追溯物理对象")
                labels[item["category"]]+=1
                seen.add(item["track_id"])
            for hidden in data["hidden_actor_review"]:
                source_fields["hidden_review"].update(hidden)
        visible_by_frame[fid]=len(seen)
    checked=coverage(times)
    if len(set(ids))!=len(ids) or not all(b>a for a,b in zip(ids,ids[1:])):
        raise ValueError("场景帧ID未严格递增")
    if labels!=Counter(row["labels_by_category"]):
        raise ValueError("可见标签总数与冻结清单不符")
    # 该冻结版本只保存可见二维框、投影框代理和相机距离。遇到新 schema 必须重新审计。
    possible_xy={"center_project_xyz_m","center_world_xyz","world_position","actor_location","footprints",
                 "world_xy","world_x","world_y","trajectory_world","ground_truth_xy_m"}
    if any(possible_xy & keys for keys in source_fields.values()):
        raise ValueError("发现以前未登记的场景逐目标坐标字段，需重评资格")
    available=int(sum(c["history"] and c["future"] for c in checked))
    gaps=np.diff(times)
    result=dict(role=role,map=scene["map"],weather=scene["weather"],episode_id=scene["episode_id"],
        group_id=scene["group_id"],scene=scene["scene_kind"],frames=len(times),view_frames=2*len(times),
        first_s=times[0],last_s=times[-1],span_s=times[-1]-times[0],min_dt_s=float(gaps.min()),max_dt_s=float(gaps.max()),
        catalog_tracks=len(actors),actor_categories=dict(Counter(actors.values())),visible_labels=dict(labels),
        distinct_visible_actor_frames=sum(visible_by_frame.values()),frame_ids=ids,timestamps_s=times,
        anchors_10Hz=len(checked),anchor_tracks_10Hz=len(checked)*len(actors),
        historical_20_capture_anchors=sum(c["history"] for c in checked),
        future_40_capture_anchors=sum(c["future"] for c in checked),complete_20_40_capture_anchors=available,
        complete_20_40_capture_track_windows=available*len(actors),independent_metric_future_center_windows=0,
        admissible_train_or_validation_windows=0,group_manifest_sha256=row["manifest_sha256"],
        map_sha256=scene["map_opendrive_sha256"],map_path=str(map_file),map_bytes=map_file.stat().st_size,
        source_fields={k:sorted(v) for k,v in source_fields.items()},manifest_fields=sorted(scene),
        camera_calibration_scope="scene-level",calibration_sides=sorted(scene["camera_calibration"]),
        files_verified=sources,file_suffix_counts=dict(file_types))
    return result


def figures(out, groups, datafile, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"]=["Microsoft YaHei","DejaVu Sans"]
    fig,axes=plt.subplots(2,1,figsize=(10,7.5),layout="constrained")
    labels={"vehicle":"车辆","vehicle_occlusion":"遮挡车辆","cyclist":"骑行者","pedestrian":"行人","negative":"无人对照"}
    select=[r for r in groups if r["role"]=="train"]
    x=np.arange(len(select)); colors=("#247788","#cc7845")
    for i,role in enumerate(ROLES):
        by_scene={r["scene"]:r for r in groups if r["role"]==role}
        axes[0].bar(x+(i-.5)*.34,[by_scene[r["scene"]]["span_s"] for r in select],width=.34,
                    color=colors[i],label=role)
    axes[0].axhline(1.9,color=".42",linestyle=":",label="20 点历史跨度 1.9 s")
    axes[0].axhline(5.9,color="#953d56",linestyle="--",label="完整 20+40 点跨度 5.9 s")
    axes[0].set(xticks=x,xticklabels=[labels[r["scene"]] for r in select],ylabel="段内首末帧跨度 / s",ylim=(0,7.2))
    axes[0].legend(ncol=2,loc="upper right")
    keys=("anchor_tracks_10Hz","complete_20_40_capture_track_windows","admissible_train_or_validation_windows")
    x=np.arange(len(keys))
    for i,role in enumerate(ROLES):
        total=[summary[role][k] for k in keys]
        bars=axes[1].bar(x+(i-.5)*.34,total,width=.34,color=colors[i],label=role)
        axes[1].bar_label(bars)
    axes[1].set(xticks=x,xticklabels=["原目录物理对象 × 10 Hz 锚点","时钟覆盖完整历史与未来","可用于米制训练或验证"],ylabel="对象窗口数",ylim=(0,90))
    fig.suptitle("N15 既有 CARLA 序列对 N22 四秒预测的覆盖")
    files=[]
    for ext in ("png","svg"):
        path=out/f"训练与验证场景的四秒窗口资格.{ext}";fig.savefig(path,dpi=160)
        files.append(dict(file=path.name,sha256=sha256(path)))
    plt.close(fig)
    write_json(out/"图表来源与哈希.json",dict(sources={datafile.name:sha256(datafile)},files=files))


def audit(root,maps,out):
    out.mkdir(parents=True,exist_ok=False)
    catalogue=root/"CARLA双视角数据清单.json"
    if sha256(catalogue)!=FROZEN:
        raise ValueError("N15 冻结总清单发生变化")
    initial=json.loads(catalogue.read_bytes())
    groups=[inspect_scene(root,maps,row) for row in initial["groups"] if row["project_role"] in ROLES]
    summary={}
    for role in ROLES:
        subset=[r for r in groups if r["role"]==role]
        totals={k:sum(r[k] for r in subset) for k in ("frames","view_frames","catalog_tracks","anchors_10Hz",
                "anchor_tracks_10Hz","complete_20_40_capture_track_windows","independent_metric_future_center_windows",
                "admissible_train_or_validation_windows","distinct_visible_actor_frames")}
        summary[role]={**totals,"episodes":len(subset),"physical_map_groups":sorted({r["group_id"] for r in subset}),
            "visible_box_occurrences":dict(sum((Counter(r["visible_labels"]) for r in subset),Counter())),
            "physical_track_categories":dict(sum((Counter(r["actor_categories"]) for r in subset),Counter()))}
    if set(summary["train"]["physical_map_groups"]) & set(summary["model_val"]["physical_map_groups"]):
        raise ValueError("训练和验证使用相同物理分组")
    datafile=out/"逐场覆盖与逐帧时刻.json"
    write_json(datafile,groups)
    keys=("role","group_id","scene","frames","view_frames","first_s","last_s","span_s","min_dt_s","max_dt_s",
          "catalog_tracks","distinct_visible_actor_frames","anchors_10Hz","anchor_tracks_10Hz","historical_20_capture_anchors",
          "future_40_capture_anchors","complete_20_40_capture_track_windows","independent_metric_future_center_windows",
          "admissible_train_or_validation_windows","group_manifest_sha256","map_sha256")
    table=out/"逐场四秒窗口分母.csv"
    with table.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");writer.writeheader();writer.writerows(groups)
    figures(out,groups,datafile,summary)
    report=dict(audit_status="completed",four_second_training_input_status="blocked_no_eligible_windows",
        n15_run=initial["run_id"],catalog_sha256=FROZEN,roles_read=list(ROLES),
        protocol={"history_steps":20,"future_steps":40,"step_s":.1,"last_plus_first_span_s":5.9,
                  "anchor_source":"independent grid per original episode; catalog identity only for offline eligibility",
                  "time_tolerance_s":1e-5},summary=summary,
        historical_inputs=["visible RGB, original shutter/frame and camera calibration","independently archived online detector/track outputs when present",
                           "matched static OpenDRIVE; unknown signals remain masked"],
        offline_only=["instance segmentation masks and visible annotation IDs","hidden actors, projected 3D box proxy and simulator camera distance",
                      "independent future metric positions required for scoring"],
        limits=["train and model_val each use one map bound to one weather condition",
                "no per-frame independent target world coordinates or actor footprints in these frozen scenes",
                "actual receiver arrival/processing timestamps and a moving-camera pose history were not recorded",
                "absence of full four-second supervision prevents assigning any CARLA prediction accuracy"],
        hashes={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    result=out/"既有CARLA四秒窗口审计.json"
    write_json(result,report)
    print(result,sha256(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=N15)
    parser.add_argument("--maps",type=Path,default=DATA/"environments/carla_0.9.16_server/CarlaUE4/Content/Carla/Maps/OpenDrive")
    parser.add_argument("--output",type=Path,default=NODES/"N22_预测模型统一比较/03_验收证据"/("n22_existing_carla_"+uuid4().hex))
    a=parser.parse_args()
    audit(a.source.resolve(),a.maps.resolve(),a.output.resolve())
