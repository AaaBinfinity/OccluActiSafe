"""只对拟合选择序列分解检测框、实物参考点与米制深度造成的定位误差。"""
from collections import Counter, defaultdict
import json
from types import SimpleNamespace

import numpy as np

from occluactisafe.evaluation.detection_metrics import _match, box_iou
from occluactisafe.evaluation.projection_metrics import dump, file_sha, json_line, records
from occluactisafe.evaluation.spd_camera_convention import project_box_corners
from occluactisafe.evaluation.spd_shutter_reference import bottom_lidar
from occluactisafe.perception.projection import bottom_contact


SOURCE_HASHES = ("1f76aaeac2a9b60d9c55d68d4d63f9b1ac0f4e37d2fc55a078be27c5c8978407",
                 "d64ca89dc4dfe8f5080ad2b925ab46ae47184c6850cf5c66e4faa865e7ebbc7e",
                 "339f2e4971b7b7feed5c56abab08d1595c50d9d12f8f386c24091a9775620807")


def bound_projection(pixel, k, pose, height):
    """离线指定世界高程；平行、背向射线明确无效。"""
    ray = pose[:3,:3] @ np.linalg.solve(k,[*pixel,1.])
    if abs(ray[2]) < 1e-10:
        raise ValueError("ray_parallel_to_plane")
    distance = (height-pose[2,3])/ray[2]
    if distance <= 0:
        raise ValueError("ray_behind_camera")
    return pose[:2,3]+distance*ray[:2]


def errors_for_box_pair(k, pose, world, camera, gt_box, observed, size):
    if camera[2] <= 0:
        raise ValueError("reference_behind_camera")
    mapped = k @ camera
    pixels = [bottom_contact(b,*size) for b in (gt_box,observed)]
    pixels.append(mapped[:2]/mapped[2])
    plane, depth = {}, {}
    for name,p in zip(("gt_box","raw_detection","projected_footprint"),pixels):
        q = np.linalg.solve(k,[*p,1.])
        xyz = (pose[:3,:3] @ (q*camera[2]/q[2])) + pose[:3,3]
        depth[name] = float(np.linalg.norm(xyz[:2]-world[:2]))
        plane[name] = float(np.linalg.norm(bound_projection(p,k,pose,world[2])-world[:2]))
    worst = {}
    for name,delta,dz in (("pixel_1",1.,0.),("pixel_2",2.,0.),("height_5cm",0.,.05),
                          ("height_10cm",0.,.10),("pixel_1_and_height_5cm",1.,.05)):
        errors = []
        for sign in (-1.,1.):
            for zsign in (-1.,1.):
                try:
                    xy = bound_projection(pixels[2]+[0.,sign*delta],k,pose,world[2]+zsign*dz)
                except ValueError:
                    errors.append(None)
                else:
                    errors.append(float(np.linalg.norm(xy-world[:2])))
        worst[name] = max(errors) if None not in errors else None
    return dict(ground_plane_m=plane,known_optical_depth_m=depth,perturbation_m=worst,
                gt_bottom_uv=list(pixels[0]),detection_bottom_uv=list(pixels[1]),true_center_uv=pixels[2].tolist())


def fit_detection_map(path):
    result = {}
    for pred in records(path):
        if pred["group"] != "fit_selection":
            continue
        tracks = [SimpleNamespace(**t) for t in pred["tracks"] if t["confirmed"] and t["missed_frames"]==0]
        actual = [SimpleNamespace(xyxy=d["xyxy"],class_id=d["original_class"],raw_index=d["raw_index"])
                  for d in pred["vru_observation"]["detections"]]
        matched,_,_ = _match(tracks,actual,.5)
        result[pred["key"]] = {tracks[i].track_id:actual[j] for i,j in matched}
    return result


def stats(values):
    kept = [x for x in values if x is not None]
    return dict(count=len(values),valid=len(kept),p50=float(np.median(kept)) if kept else None,
                p95=float(np.percentile(kept,95)) if kept else None)


def diagnose(g, input_folder, stereo_folder, out):
    predictions = input_folder/"拟合集双侧RGB推理.jsonl"
    frozen = stereo_folder/"各源量测与双目对应冻结.jsonl"
    scores = stereo_folder/"选择折逐框评分及关联原值.jsonl"
    paths = (predictions,frozen,scores)
    if tuple(map(file_sha,paths)) != SOURCE_HASHES:
        raise ValueError("fit_only_inputs_changed")
    raw_boxes = fit_detection_map(predictions)
    pairs = {p["pair_id"]:p for p in records(frozen) if p["group"]=="fit_selection"}
    if len(pairs)!=152 or len(raw_boxes)!=304:
        raise ValueError("unexpected_fit_frame_count")
    denominators = defaultdict(Counter)
    delta = defaultdict(list)
    envelopes = defaultdict(list)
    with (out/"选择序列逐框接点与误差分解.jsonl").open("w",encoding="utf-8") as stream:
        for group in records(scores):
            if group.get("arm")!="baseline":
                continue
            pair = pairs[group["pair_id"]]
            side,seq = group["side"],pair["seq"]
            fid, size = pair["frames"][side],pair["sizes"][side]
            key = f"spd_{side}_{seq}_{fid}"
            k,_,pose,lidar = g.camera(side,seq,fid)
            relative = np.linalg.solve(pose,lidar)
            labels = {lab["token"]:lab for lab in g.document(g.base/side/g.rows[side,seq,fid]["label_camera_std_path"])}
            for ref in group["refs"]:
                token, band = ref["camera_token"],ref["distance_band"]
                sample = dict(key=key,site=pair["site"],side=side,token=token,distance_band=band,
                              track_id=ref["track_id"],gt_xyxy=ref["gt_xyxy"],occlusion=ref["occlusion"],
                              truncation=ref["truncation"])
                lbl, gt_box = labels[token], np.asarray(ref["gt_xyxy"])
                corners = project_box_corners(lbl,relative,k,None)
                if corners is not None:
                    clips = np.clip(corners,[0,0,0,0],[size[0],size[1],size[0],size[1]])
                    if np.all(clips[2:]>clips[:2]):
                        ratio = (gt_box[2:]-gt_box[:2])/(clips[2:]-clips[:2])
                        sup = float(np.max(np.abs(clips-gt_box)))
                        iou = float(box_iou(clips,gt_box))
                        sample.update(clipped_cuboid_xyxy=clips.tolist(),box_dimension_ratio=ratio.tolist(),
                                      box_iou=iou,max_edge_difference_px=sup)
                        envelopes[side,ref["occlusion"],ref["truncation"]].append((sup,iou,*ratio))
                reason = "no_matching_track"
                if ref["track_id"] is not None:
                    det = raw_boxes[key][ref["track_id"]]
                    truth = bottom_lidar(lbl)
                    sample.update(raw_detection_xyxy=det.xyxy,raw_detection_index=det.raw_index)
                    try:
                        v = errors_for_box_pair(k,pose,(lidar@truth)[:3],(relative@truth)[:3],
                                                gt_box,det.xyxy,size)
                    except ValueError as exc:
                        reason = str(exc)
                    else:
                        reason = "scored"
                        sample.update(v)
                        for name in ("ground_plane_m","known_optical_depth_m","perturbation_m"):
                            for arm,value in v[name].items():
                                for source in (side,"both"):
                                    delta[source,band,name,arm].append(value)
                for source in (side,"both"):
                    denominators[source,band][reason] += 1
                json_line(stream,dict(sample,reason=reason))
    summary = dict(fit_sequences=len({p["seq"] for p in pairs.values()}),paired_frames=len(pairs),
        source_sha256={p.name:sha for p,sha in zip(paths,SOURCE_HASHES)},denominators=[
        dict(side=k[0],band=k[1],counts=v) for k,v in sorted(denominators.items())],
        error_summary=[dict(side=k[0],band=k[1],metric=k[2],arm=k[3],**stats(v)) for k,v in sorted(delta.items())],
        cuboid_envelopes=[])
    for (s,o,tr),v in sorted(envelopes.items()):
        a=np.asarray(v)
        summary["cuboid_envelopes"].append(dict(side=s,occlusion=o,truncation=tr,count=len(a),
             all_edges_within_point1px=int((a[:,0]<=.1).sum()),median_iou=float(np.median(a[:,1])),
             median_width_ratio=float(np.median(a[:,2])),median_height_ratio=float(np.median(a[:,3]))))
    dump(out/"拟合框与深度诊断摘要.json",summary)
    return summary
