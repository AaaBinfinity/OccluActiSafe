"""N22 来源审计。真实 RGB 历史与官方离线参考分别读取、生成，配对只在评分时使用。"""
from bisect import bisect_right
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from occluactisafe.data.spd_projection import SPDGeometry,VEHICLE
from occluactisafe.data.spd_perception import CLASS_MAP
from occluactisafe.evaluation.projection_metrics import (
    COARSE,file_sha,records,select_current_tracks,score_published_frame)
from occluactisafe.evaluation.spd_shutter_reference import bottom_lidar,interpolate_camera
from occluactisafe.perception.types import TrackNamespace
from occluactisafe.perception.video_fusion import project_frame

NODES=Path("artifacts/节点资料")
N18=NODES/"N18_相机标定与视频融合/02_运行产物/n18_projection_98c4d5180e5b4ec090083766a21ea249"
N07=NODES/"N07_GRU训练/01_最终结果/last_n07_fcb1259dedf24738a9265586e9f4df38"
N04=NODES/"N04_窗口预处理/01_最终结果/last_n04_fd47055e0f80407a87a0e05199e53a8a"
DEV_FILES={"拟合序列双帧路面标定.json":"90f25d37e56dfe4d6c39dc4ee8f06f2601019ed4d2e3933a80dc0beea249a054",
           "真实像素轨迹与投影审计.jsonl":"30b57cdb45260b86456d454e77e0bbf407b5e36496c01a6cdad2865902a5178e",
           "逐帧双侧时钟与内外参.jsonl":"035713cfcc27cd7d4d0604c5aaa9c2c0707f59840296385c89737d898d9efad2",
           "逐帧逐目标离线定位评分.jsonl":"d5c0729570290632fcdfacdeceafad149a3bfac59642a729ce86fa6578233cbc",
           "真实SPD投影及配对结果.json":"42bcfe41bf5621b679773294db90ee8345debf16a7143cb0090acc573eb44daf"}


def verified(path,digest):
    if file_sha(path)!=digest:
        raise ValueError(f"输入身份改变：{path}")
    return path


def development(dataset):
    base=dataset/N18/"spd"
    for file,h in DEV_FILES.items():
        verified(base/file,h)
    frames={r["key"]:dict(key=r["key"],side=r["side"],seq=r["sequence"],fid=r["frame"],site=r["site"],
        ts=int(r["capture_us"]),ready=round(r["replay_source_available_s"]*1e6),role="known_site_development",
        projection=r["frame_status"]) for r in records(base/"逐帧双侧时钟与内外参.jsonl")}
    if len(frames)!=4275 or len({r["seq"] for r in frames.values()})!=11:
        raise ValueError("N18 开发范围变化")
    for r in records(base/"真实像素轨迹与投影审计.jsonl"):
        frames[r["key"]]["tracks"]=r["tracks"]
    return frames


def validate_rgb(dataset,rundir,g,allowed,writer):
    """该函数只接受真实独立检测结果与发布标定，不打开图像标签。"""
    receipt=json.loads((rundir/"真实验证RGB回执.json").read_bytes())
    if (receipt["status"]!="completed" or receipt["frames"]!=2885 or
        receipt["inference"]["weight_sha256"]!="1af377ba4af101f93c2c602c99b78763a4954af424e96ba9129e483419403f3f"):
        raise ValueError("N22 真实验证 RGB 未封存")
    ledger=verified(rundir/receipt["ledger"],receipt["inference"]["ledger_sha256"])
    planes=json.loads((dataset/N18/"spd/拟合序列双帧路面标定.json").read_bytes())
    g.planes={site:tuple(r["ground_plane"]) for site,r in planes.items() if "ground_plane" in r}
    result={}
    for pred in records(ledger):
        k=pred["key"];side,seq,fid=pred["side"],pred["sequence_id"],pred["frame_id"]
        if k not in allowed or allowed[k]["project_role"]!="model_val" or allowed[k]["image_sha256"]!=pred["rgb_sha256"]:
            raise ValueError("验证轨迹的图像或角色有误")
        ts=int(pred["timestamp_us"]); clock=ts/1e6
        ns=TrackNamespace("vehicle" if side==VEHICLE else "roadside",side,pred["episode_id"])
        site=pred["site"]
        engine,meta=g.projector(site,side,seq,fid,pred["width"],pred["height"])
        tracks,dropped=select_current_tracks(pred,ns,fid,clock)
        ready=clock+max(pred["detection_tracking_ms"],pred["vru_end_to_end_ms"])/1000
        start=perf_counter()
        _,converted=project_frame(tracks,namespace=ns,frame_id=int(fid),capture_s=clock,width=pred["width"],
            height=pred["height"],usable_s=ready,clock_domain="spd-source-replay",map_id=site,
            coordinate_frame_id="spd-world-"+site,projector=engine,pixel_frame_id=fid)
        ready+=perf_counter()-start
        for row in converted:
            row["source_available_s"]=ready
        result[k]=dict(key=k,side=side,seq=seq,fid=fid,site=site,ts=ts,ready=round(ready*1e6),role="model_val",
                       tracks=converted,projection=meta.get("reason","ok"))
        writer.write(json.dumps(dict(key=k,capture_us=ts,ready_us=round(ready*1e6),calibration=meta,
            tracks=converted,dropped=dropped),separators=(",",":"))+"\n")
    if set(result)!={k for k,r in allowed.items() if r["project_role"]=="model_val"}:
        raise ValueError("验证像素轨迹分母不全")
    return result


def pose_at(g,vehicle_seq,ts):
    nav=g.pose_samples.get(vehicle_seq,[])
    j=bisect_right(nav,(ts,"\uffff"))-1
    if j<0 or not 0<=ts-nav[j][0]<=200000 or (j>0 and nav[j][0]==nav[j-1][0]):
        return None,None
    stamp,fid=nav[j]
    pose=g.camera(VEHICLE,vehicle_seq,fid)[3]
    yaw=math.atan2(pose[1,0],pose[0,0])
    return (float(pose[0,3]),float(pose[1,3]),yaw),dict(vehicle_seq=vehicle_seq,frame=fid,pose_us=stamp,age_us=ts-stamp)


def offline_labels(g,frame):
    side,seq,fid=frame["side"],frame["seq"],frame["fid"]
    official=g.rows[side,seq,fid]
    labels=g.document(g.base/side/official["label_camera_std_path"])
    if len({r["token"] for r in labels})!=len(labels):
        raise ValueError("官方 camera token 不唯一")
    _,_,nominal,lidar=g.camera(side,seq,fid)
    relative=np.linalg.solve(nominal,lidar)
    try:
        causal=g.capture_pose(seq,fid)[0] if side==VEHICLE else nominal
    except ValueError:
        causal=None
    bracketed,_,_=interpolate_camera(g,side,seq,fid)
    by_token={}
    for r in labels:
        xyz=relative@bottom_lidar(r)
        fine=CLASS_MAP.get(r["type"])
        by_token[r["token"]]=dict(id=str(r["track_id"]),raw_type=r["type"],fine=fine,category=COARSE.get(fine),
            historical_xy=None if causal is None else (causal@xyz)[:2].tolist(),
            reference_xy=None if bracketed is None else (bracketed@xyz)[:2].tolist())
    if frame["role"]=="model_val":
        refs,_,_=score_published_frame(g,side,seq,fid,labels,frame["tracks"],1920,1080)
        frame["offline_matches"]={r["camera_token"]:(r["track_id"],r["reason"]) for r in refs}
    return by_token


def tfd_overlap(root,frames):
    path=verified(root/N04/"split_manifest.json","cde5d65868b0d6a586eca85f3fc97c938116ed83bec479e2fe4848a0932a5c87")
    inventory=verified(root/N07/"input_inventory.jsonl","e2a556402edb5a34f25386bab041dc00caef1e271470d12f8661ef8c4833feea")
    used={r["source_file"] for r in records(inventory) if r["role"] in ("train","model_val")}
    tfd=defaultdict(list)
    for r in json.loads(path.read_bytes())["files"]:
        if r["source_file"] in used:
            site=r["location_id"].split(":",1)[-1].split("-")[0].replace("#","")
            # TFD 地图/路口名可含前导零、'_po'等后缀；保留原名供审计。
            idx="".join(ch for ch in site if ch.isdigit())
            if idx:
                tfd["yizhuang"+idx.zfill(2)].append(r)
    groups=defaultdict(list)
    for f in frames.values():
        groups[f["role"],f["site"],f["side"],f["seq"]].append(f["ts"]/1e6)
    answer=[]
    for (role,site,side,seq),t in sorted(groups.items()):
        a,b=min(t),max(t)
        intersect=[r["source_file"] for r in tfd[site] if float(r["start_time"])<=b and float(r["end_time"])>=a]
        answer.append(dict(role=role,site=site,side=side,sequence=seq,start_s=a,end_s=b,frames=len(t),
            registered_tfd_at_site=len(tfd[site]),overlapping_tfd_files=intersect,
            shared_physical_target_id="unknown_no_cross_dataset_id",
            conclusion="published_intervals_disjoint" if not intersect and tfd[site] else "identity_not_determined"))
    return dict(n04_group_sha256=file_sha(path),n07_inventory_sha256=file_sha(inventory),used_tfd_files=len(used),
                tfd_registered_matched_to_location=sum(map(len,tfd.values())),physical_overlap_proven=False,
                assumption="按两个发布的时间戳字段作数字区间对照；跨数据集统一时钟和目标身份无公开对应。",rows=answer)
