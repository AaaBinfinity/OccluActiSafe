"""复核 N18 实际取得的拟合点云、刚体外参及相机快门时钟；IDE 可直接运行。"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from occluactisafe.data.adapters.spd import sha256_file
from occluactisafe.data.spd_lidar_inputs import select_fit_frames
from occluactisafe.data.spd_projection import SPDGeometry, VEHICLE, transform


def audit(dataset_root, manifest):
    receipt = json.loads(manifest.read_text("utf-8"))
    selected = select_fit_frames(dataset_root)
    if (receipt["status"] != "completed" or {r["key"] for r in selected} !=
            {r["key"] for r in receipt["frames"]} or len(selected) != len(receipt["frames"])):
        raise ValueError("点云清单未完成或与拟合白名单不符")
    geometry = SPDGeometry(dataset_root/"V2X-Seq-SPD")
    clouds, rigs = [], []
    for item in receipt["frames"]:
        path = Path(item["absolute_path"])
        if sha256_file(path) != item["sha256"]:
            raise ValueError("点云字节与下载回执不符")
        with path.open("rb") as stream:
            header = stream.read(2048).split(b"DATA ",1)[0]
        clouds.append(dict(key=item["key"],sha256=item["sha256"],
            points=int(re.search(rb"\nPOINTS (\d+)",header)[1]),encoding=item["pcd_encoding"]))
        if item["side"] != VEHICLE:
            continue
        seq,fid = item["sequence_id"],item["frame_id"]
        meta = geometry.rows[VEHICLE,seq,fid]
        def get(key):
            return geometry.document(geometry.base/VEHICLE/meta[key])
        _,_,camera_on_lidar_clock,_ = geometry.camera(VEHICLE,seq,fid)
        shutter, support = geometry.capture_pose(seq,fid)
        lidar_to_novatel = transform(get("calib_lidar_to_novatel_path"))
        lidar_to_camera = transform(get("calib_lidar_to_camera_path"))
        points = []
        for obj in get("label_lidar_std_path"):
            loc = obj["3d_location"]
            if obj["type"] in ("Car","Van","Truck","Bus") and 5 <= np.hypot(loc["x"],loc["y"]) <= 30:
                points.append(dict(track_id=obj["track_id"],bottom_z_lidar_m=loc["z"]-obj["3d_dimensions"]["h"]/2))
        rigs.append(dict(key=item["key"],site=item["site"],
            image_minus_lidar_ms=(int(meta["image_timestamp"])-int(meta["pointcloud_timestamp"]))/1000.,
            pose_support_frames_us=support,image_pose_method="past_lidar_clock_poses_causal_extrapolation",
            extrapolated_minus_nominal_camera_xy_m=float(np.linalg.norm(shutter[:2,3]-camera_on_lidar_clock[:2,3])),
            camera_minus_lidar_origin_z_in_lidar_axes_m=float(np.linalg.inv(lidar_to_camera)[2,3]),
            lidar_minus_novatel_origin_z_in_novatel_axes_m=float(lidar_to_novatel[2,3]),
            nearby_vehicle_label_bottoms=points))
    offsets = [v["image_minus_lidar_ms"] for v in rigs]
    delta = [v["extrapolated_minus_nominal_camera_xy_m"] for v in rigs]
    z = [o["bottom_z_lidar_m"] for v in rigs for o in v["nearby_vehicle_label_bottoms"]]
    return dict(pointcloud_receipt_sha256=sha256_file(manifest),frames=clouds,vehicle_rig_frames=rigs,
                frame_count=len(clouds),pcd_points=sum(r["points"] for r in clouds),
                body_frames=len(rigs),shutter_minus_lidar_ms_min_max=[min(offsets),max(offsets)],
                extrapolated_minus_nominal_camera_horizontal_m_min_max=[min(delta),max(delta)],
                near_vehicle_label_frame_objects=len(z),label_bottom_z_lidar_m_min_max=[min(z),max(z)] if z else None,
                sources_sha256=geometry.digests,
                interpretation="刚体外参给出传感器之间的量，不包含到道路表面的高度。"
                "同侧5–30m车辆标签底面是离线、随距离及道路起伏变化的参照；逐帧快门位姿使用历史导航外推，"
                "欠缺独立光学快门位姿真值。真实地面拟合需用已取的物理路面回波独立验证。")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path(os.environ.get("OAS_DATASET_ROOT","H:/OccluActiSafeDataset")))
    args=parser.parse_args()
    root=args.data_root.resolve()
    directory=root/"补充输入/N18/n18_spd_fit_lidar_v1"
    value=audit(root,directory/"拟合点云来源与完整性.json")
    output=directory/"拟合点云安装与时刻审计.json"
    output.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(output,sha256_file(output),{k:value[k] for k in ("pcd_points","near_vehicle_label_frame_objects",
          "label_bottom_z_lidar_m_min_max","shutter_minus_lidar_ms_min_max",
          "extrapolated_minus_nominal_camera_horizontal_m_min_max")})


if __name__=="__main__":
    main()
