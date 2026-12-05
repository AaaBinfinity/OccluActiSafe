"""用 SPD 拟合分区发布的图像框与立体框独立核查像素坐标约定，仅用于离线审计。"""
from collections import defaultdict
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from occluactisafe.data.spd_perception import CLASS_MAP
from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE, SPDGeometry
from occluactisafe.evaluation.detection_metrics import box_iou


_SIGNS = np.asarray(list(product((-.5,.5), repeat=3)))


def project_box_corners(label, lidar_to_camera, matrix, distortion):
    """官方盒的几何中心和绕 LiDAR z 的 yaw；只对八角点均在成像面前的盒评分。"""
    dims, center = label["3d_dimensions"], label["3d_location"]
    cs, sn = np.cos(label["rotation"]), np.sin(label["rotation"])
    yaw = np.asarray(((cs,-sn,0.),(sn,cs,0.),(0.,0.,1.)))
    corners = (_SIGNS*[dims[k] for k in "lwh"]) @ yaw.T + [center[k] for k in "xyz"]
    camera = corners @ lidar_to_camera[:3,:3].T + lidar_to_camera[:3,3]
    if (camera[:,2] <= 0).any():
        return None
    pixels, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), matrix, distortion)
    uv = pixels.reshape(-1,2)
    return np.r_[uv.min(axis=0),uv.max(axis=0)]


def audit_published_camera_convention(geometry, split, write_observation):
    """每个路口最后一个冻结拟合序列独立复核；不读取 N17 开发/确认或项目测试标签。"""
    frame_keys = defaultdict(list)
    for key in split["train_keys"]:
        if key.startswith("spd_"):
            _, side, seq, fid = key.split("_")
            frame_keys[side,seq].append(fid)
    values = defaultdict(list)
    samples, exclusions = [], defaultdict(int)
    for site, groups in split["sites"].items():
        seqs = sorted(x.rsplit("-",1)[1] for x in groups["fit_episodes"])
        for seq in seqs:
            fold = "heldout_fit_sequence" if seq == seqs[-1] else "fit"
            for side in (VEHICLE,ROADSIDE):
                frames = sorted(frame_keys[side,seq])
                for index in np.linspace(0,len(frames)-1,num=min(8,len(frames)),dtype=int):
                    fid = frames[index]
                    row = geometry.rows[side,seq,fid]
                    k,d,camera_pose,lidar_pose = geometry.camera(side,seq,fid)
                    lidar_camera = np.linalg.solve(camera_pose,lidar_pose)
                    lenses = {"cam_K":(k,None),"cam_K_plus_D":(k,d)}
                    intr = geometry.document(geometry.base/side/row["calib_camera_intrinsic_path"])
                    if "P" in intr:
                        lenses["P"] = (np.asarray(intr["P"]).reshape(3,4)[:3,:3],None)
                    samples.append({"site":site,"fold":fold,"side":side,"sequence":seq,"frame":fid})
                    for label in geometry.document(geometry.base/side/row["label_camera_std_path"]):
                        cls = CLASS_MAP.get(label["type"])
                        if cls not in ("vehicle","cyclist","pedestrian"):
                            exclusions["unsupported_class"] += 1
                            continue
                        if int(label["truncated_state"]) or int(label["occluded_state"]):
                            exclusions["not_fully_visible"] += 1
                            continue
                        truth = np.asarray([label["2d_box"][n] for n in ("xmin","ymin","xmax","ymax")])
                        for convention,(matrix,distortion) in lenses.items():
                            box = project_box_corners(label,lidar_camera,matrix,distortion)
                            if box is None:
                                exclusions["projection_behind_camera_by_lens"] += 1
                                continue
                            center = (box[:2]+box[2:]-truth[:2]-truth[2:])*.5
                            ce, iou = float(np.linalg.norm(center)),box_iou(box,truth)
                            values[side,fold,convention].append((ce,iou))
                            write_observation(dict(site=site,fold=fold,side=side,sequence=seq,frame=fid,
                                                   camera_token=label["token"],real_class=cls,convention=convention,
                                                   reference_xyxy=truth.tolist(),projected_xyxy=box.tolist(),
                                                   center_error_px=ce,iou=iou))
    metrics = []
    for (side,fold,convention), observations in sorted(values.items()):
        a = np.asarray(observations)
        metrics.append(dict(side=side,fold=fold,convention=convention,n=len(a),
                            center_median_px=float(np.median(a[:,0])),center_p95_px=float(np.percentile(a[:,0],95)),
                            median_iou=float(np.median(a[:,1]))))
    return {"samples":samples,"metrics":metrics,"exclusions":dict(exclusions),
            "protocol":"每个V3拟合序列、每侧均匀取至多8个冻结帧；无遮挡未截断的正式三类盒。"
            "以官方外参将3D盒八角投到图上，与官方2D框比中心像素误差及IoU。"
            "框与外参共享官方来源，只用于确认发布像素约定，不能据此宣称独立场地米制精度。"}


def main(argv=None):
    root = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset"))
    artifacts = root/"artifacts"/"节点资料"
    default_split = artifacts/"N17_检测器比较"/"02_运行产物"/"n17_site_20261205"/"partition"/"split.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spd", type=Path,default=root/"V2X-Seq-SPD")
    parser.add_argument("--split", type=Path,default=default_split)
    parser.add_argument("--output-parent",type=Path,default=artifacts/"N18_相机标定与视频融合"/"04_开发与复核")
    args = parser.parse_args(argv)
    run = args.output_parent/f"n18_camera_convention_{uuid4().hex}"
    run.mkdir(parents=True,exist_ok=False)
    split_bytes = args.split.read_bytes()
    geometry = SPDGeometry(args.spd)
    with (run/"拟合分区逐框重投影原值.jsonl").open("w",encoding="utf-8") as stream:
        def write_observation(value):
            stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
        summary = audit_published_camera_convention(geometry,json.loads(split_bytes),write_observation)
    summary.update(split_sha256=hashlib.sha256(split_bytes).hexdigest(),run_id=run.name,
                   audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name,payload in (("拟合序列发布图针孔约定核查.json",summary),("实际核查输入哈希.json",geometry.digests)):
        (run/name).write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    print(run)
    print(json.dumps(summary["metrics"],ensure_ascii=False))


if __name__ == "__main__":
    main()
