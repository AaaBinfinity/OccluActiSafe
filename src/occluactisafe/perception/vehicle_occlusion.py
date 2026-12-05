"""按单源同帧已见车辆框估计可能遮挡的地面格，保留未知占用。"""
from collections import Counter
import math

import numpy as np

from occluactisafe.perception.video_visibility import visibility_audit


def mask_runs(mask):
    starts = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)))
    ends = mask & ~np.pad(mask[:, 1:], ((0, 0), (0, 1)))
    rows, left = np.where(starts)
    return np.column_stack((rows, left, np.where(ends)[1] + 1)).tolist()


def run_mask(runs, shape):
    mask = np.zeros(shape, dtype=bool)
    for row, left, right in runs:
        mask[row, left:right] = True
    return mask


def possible_vehicle_occlusion(frame, observations, pose, plane, size, *, half_extent_m=60., resolution_m=2.):
    """按相机采集时刻及该源回放可用时间处理；不表示道路上间接接收时间。"""
    k = frame["camera_K"]
    side, sequence, fid = frame["side"], frame["sequence"], frame["frame"]
    capture = frame["capture_us"] / 1e6
    usable = frame["replay_source_available_s"]
    if not math.isfinite(usable) or usable < capture:
        raise ValueError("源端回放时间早于采集")
    if any(us > frame["capture_us"] for _, us in frame["pose_source_times"]):
        raise ValueError("采集位姿使用未来时间")
    result = visibility_audit(k, pose, *size, plane, half_extent_m=half_extent_m,
                              resolution_m=resolution_m, published_affine=side == "infrastructure-side")
    result.update(possible_occluded_cells=0 if result["status"] == "ok" else None,
                  possible_occluded_row_runs=[], eligible_vehicles=[], excluded_tracks={})
    counts = Counter()
    for track in observations:
        if (track["sensor_id"] != side or track["episode_id"] != f"{frame['site']}-{sequence}"
                or track["frame_id"] != f"{side}:{sequence}:{fid}"
                or not math.isclose(track["capture_s"], capture, rel_tol=0, abs_tol=1e-7)):
            counts["非本源同帧观测"] += 1
            continue
        if not capture <= track["source_available_s"] <= usable:
            counts["当前时刻不可用"] += 1
            continue
        if track["category"] != "vehicle":
            counts["非车辆类别"] += 1
            continue
        if not track["valid"] or result["status"] != "ok":
            counts["接地点或相机无效"] += 1
            continue
        box = np.asarray(track["xyxy"], dtype=float)
        xy = np.asarray(track["xy_m"], dtype=float)
        uv = np.asarray(track["contact_uv"], dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all() or not np.all(box[2:] > box[:2])
                or xy.shape != (2,) or not np.isfinite(xy).all() or uv.shape != (2,) or not np.isfinite(uv).all()):
            counts["非法边框或地面接点"] += 1
            continue
        result["eligible_vehicles"].append(dict(track_id=track["track_id"], xyxy=box.tolist(),
                contact_uv=uv.tolist(), xy_m=xy.tolist(), capture_s=capture, source_available_s=track["source_available_s"]))
    result["excluded_tracks"] = dict(counts)
    result["evaluated_occluders"] = len(result["eligible_vehicles"])
    if not result["eligible_vehicles"]:
        return result

    inside = run_mask(result["inside_image_row_runs"], result["shape_rows_cols"])
    rows, cols = np.where(inside)
    xmin, ymin = result["grid_bounds_xy_m"][:2]
    x = xmin + (cols + .5) * resolution_m
    y = ymin + (rows + .5) * resolution_m
    a, b, c, d = plane
    z = -(a*x + b*y + d) / c
    pose = np.asarray(pose, dtype=float)
    camera = pose[:3, 3]
    optical = (np.column_stack((x, y, z)) - camera) @ np.linalg.inv(pose[:3, :3]).T
    uvw = optical @ np.asarray(k).T
    u, v = (uvw[:, :2] / uvw[:, 2:3]).T
    distance = np.hypot(x - camera[0], y - camera[1])
    possible = np.zeros(len(rows), dtype=bool)
    for vehicle in result["eligible_vehicles"]:
        left, top, right, bottom = vehicle["xyxy"]
        contact_range = math.dist(vehicle["xy_m"], camera[:2])
        hits = ((u >= left) & (u <= right) & (v >= top) & (v <= bottom) & (distance > contact_range))
        possible |= hits
        vehicle.update(observed_planar_range_m=contact_range, possible_cells=int(hits.sum()))
    mask = np.zeros_like(inside)
    mask[rows[possible], cols[possible]] = True
    result["possible_occluded_row_runs"] = mask_runs(mask)
    result["possible_occluded_cells"] = int(mask.sum())
    return result
