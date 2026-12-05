"""仅供事后评分。以包围快门的发布导航位姿计算独立参考，保留原预测及距离分带。"""
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE
from occluactisafe.evaluation.projection_metrics import dump, file_sha, json_line, location_summary, records


CATALOG_SHA = "259e40edcf791296b2194f190f095c51213df7cc834cf0b19aab83d93e0a7881"


def interpolate_camera(g, side, seq, fid, max_gap_us=200_000):
    """使用同物理序列的前后导航样本，端点不足或重复时间拒绝。"""
    row = g.rows[side,seq,fid]
    if side == ROADSIDE:
        return g.camera(side,seq,fid)[2], [], "fixed_published"
    if side != VEHICLE:
        raise ValueError("unexpected_source")
    shutter = int(row["image_timestamp"])
    ordered = g.pose_samples[seq]
    i = bisect_left(ordered,(shutter,""))
    if i < len(ordered) and ordered[i][0] == shutter:
        if i+1 < len(ordered) and ordered[i+1][0] == shutter:
            return None, [], "ambiguous_navigation_timestamp"
        t, f = ordered[i]
        return g.camera(side,seq,f)[2], [(t,f)], "exact"
    if i == 0 or i == len(ordered):
        return None, [], "shutter_outside_navigation_support"
    a, b = ordered[i-1], ordered[i]
    support = [a,b]
    if b[0] - a[0] > max_gap_us:
        return None, support, "navigation_gap_over_200ms"
    if (i >= 2 and ordered[i-2][0] == a[0]) or (i+1 < len(ordered) and ordered[i+1][0] == b[0]):
        return None, support, "ambiguous_navigation_timestamp"
    pa, pb = [g.camera(side,seq,f)[2] for _,f in support]
    fraction = (shutter-a[0]) / (b[0]-a[0])
    result = np.eye(4)
    result[:3,3] = pa[:3,3] + fraction*(pb[:3,3]-pa[:3,3])
    result[:3,:3] = Slerp([0.,1.], Rotation.from_matrix([pa[:3,:3],pb[:3,:3]]))([fraction]).as_matrix()[0]
    return result,support,"offline_bracketed"


def bottom_lidar(label):
    center = label["3d_location"]
    return np.array([center["x"],center["y"],center["z"]-label["3d_dimensions"]["h"]/2,1.])


def checked_main_inputs(run):
    cp = run/"产物清单.json"
    if file_sha(cp) != CATALOG_SHA:
        raise ValueError("original_main_catalog_changed")
    table = {r["path"]:r for r in json.loads(cp.read_bytes())}
    hashes = {}
    for name in ("spd/逐帧逐目标离线定位评分.jsonl","spd/逐帧双侧时钟与内外参.jsonl","spd/真实SPD投影及配对结果.json"):
        path = run/name
        hashes[name] = file_sha(path)
        if hashes[name] != table[name]["sha256"] or path.stat().st_size != table[name]["bytes"]:
            raise ValueError("sealed_main_input_changed")
    return hashes


def rescore(g, run, out):
    hashes = checked_main_inputs(run)
    meta = {r["key"]:r for r in records(run/"spd/逐帧双侧时钟与内外参.jsonl")}
    archive = json.loads((run/"spd/真实SPD投影及配对结果.json").read_bytes())
    stats = defaultdict(list)
    reasons, available, sensitivity = Counter(), Counter(), defaultdict(list)
    seen = set()
    with (out/"逐目标同分母参考复算.jsonl").open("w",encoding="utf-8") as raw:
        for row in records(run/"spd/逐帧逐目标离线定位评分.jsonl"):
            key = row["key"]
            if key in seen:
                raise ValueError("duplicate_frozen_frame")
            seen.add(key)
            ctx = meta[key]
            side, seq, fid = ctx["side"],ctx["sequence"],ctx["frame"]
            official = g.rows[side,seq,fid]
            if (int(official["image_timestamp"]),int(official["pointcloud_timestamp"])) != (ctx["capture_us"],ctx["pointcloud_us"]):
                raise ValueError("frame_time_changed")
            k,_,nominal,lidar = g.camera(side,seq,fid)
            if not np.allclose(lidar,ctx["nominal_lidar_to_world"],rtol=0,atol=1e-9):
                raise ValueError("frame_extrinsic_changed")
            capture, support, status = interpolate_camera(g,side,seq,fid)
            available[side+"/"+status] += 1
            relative = np.linalg.solve(nominal,lidar)
            labels = g.document(g.base/side/official["label_camera_std_path"])
            by_token = {r["token"]:r for r in labels}
            if len(by_token) != len(labels):
                raise ValueError("ambiguous_annotation_token")
            values = []
            for ref in row["references"]:
                label = by_token[ref["camera_token"]]
                xyz = bottom_lidar(label)
                previous = (lidar @ xyz)[:2]
                if not np.allclose(previous,ref["ground_truth_xy_m"],rtol=0,atol=1e-6):
                    raise ValueError("reference_world_changed")
                mini = {f:ref[f] for f in ("fine_class","occlusion","track_id","distance_band","error_m","reason")}
                mini["side"] = side
                stats["nominal_all"].append(mini)
                next_xy = error = shifted = None
                if capture is not None:
                    stats["nominal_common"].append(mini)
                    next_xy = (capture @ relative @ xyz)[:2]
                    shifted = float(np.linalg.norm(next_xy-previous))
                    sensitivity[side+"/"+ref["distance_band"]].append(shifted)
                    if ref["error_m"] is not None:
                        error = float(np.linalg.norm(np.asarray(ref["projected_xy_m"])-next_xy))
                    stats["shutter_common"].append(dict(mini,error_m=error))
                else:
                    reasons[side+"/"+status] += 1
                values.append(dict(token=ref["camera_token"],distance_band=ref["distance_band"],
                    nominal_range_m=ref["sensor_distance_m"],category=ref["fine_class"],occlusion=ref["occlusion"],
                    track_id=ref["track_id"],projection_reason=ref["reason"],projected_xy_m=ref.get("projected_xy_m"),
                    published_lidar_bottom=xyz[:3].tolist(),nominal_xy_m=previous.tolist(),
                    shutter_xy_m=None if next_xy is None else next_xy.tolist(),shift_m=shifted,
                    nominal_error_m=ref["error_m"],shutter_error_m=error))
            json_line(raw,dict(key=key,capture_us=ctx["capture_us"],pointcloud_us=ctx["pointcloud_us"],
                support_status=status,source_time_us_frame=support,shutter_camera_to_world=
                None if capture is None else capture.tolist(),targets=values))
    if seen != meta.keys() or len(seen)!=archive["frames"]:
        raise ValueError("frozen_frame_coverage_changed")
    summary = {arm:location_summary(v) for arm,v in stats.items()}
    if summary["nominal_all"] != archive["location"]:
        raise ValueError("nominal_location_summary_does_not_reproduce_main")
    summary.update(source_sha256=hashes,frames=len(seen),support_frames=dict(available),
        no_reference_target_frames=dict(reasons),target_shift_m={key:dict(count=len(v),p50=float(np.median(v)),
            p95=float(np.percentile(v,95))) for key,v in sensitivity.items()})
    dump(out/"快门与名义时刻同分母定位.json",summary)
    return summary
