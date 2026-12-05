"""双侧图像观测的空间射线配对。输入不含物理目标 ID、标签或未来轨迹。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class StereoView:
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    capture_s: float

    def ray(self, uv):
        d = self.camera_to_world[:3,:3] @ np.linalg.solve(self.intrinsics,[*uv,1.])
        return d / np.linalg.norm(d)

    def reproject(self, xyz):
        camera = np.linalg.solve(self.camera_to_world, [*xyz,1.])
        pixel = self.intrinsics @ camera[:3]
        return pixel[:2] / pixel[2] if pixel[2] > .05 else None


def color_signature(rgb, xyxy):
    x1,y1,x2,y2 = xyxy
    crop = rgb[int(.75*y1+.25*y2):int(.25*y1+.75*y2),
               int(.75*x1+.25*x2):int(.25*x1+.75*x2)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv],[0,1,2],None,[12,4,4],[0,180,0,256,0,256]).ravel()
    return np.sqrt(hist / hist.sum())


def triangulate(left, right, left_uv, right_uv):
    """返回两条有正深度射线的最近点中点及夹角和空间残差。"""
    origins = [v.camera_to_world[:3,3] for v in (left,right)]
    a,b = left.ray(left_uv),right.ray(right_uv)
    sin_angle = np.linalg.norm(np.cross(a,b))
    if sin_angle < math.sin(math.radians(5.)):
        return None
    t,_res,_rank,_singular = np.linalg.lstsq(np.stack((a,-b),axis=1),origins[1]-origins[0],rcond=None)
    if min(t) <= .05:
        return None
    pa,pb = origins[0]+t[0]*a, origins[1]+t[1]*b
    return (pa+pb)/2, float(np.linalg.norm(pa-pb)),float(np.degrees(np.arcsin(np.clip(sin_angle,0.,1.))))


def pair_views(left, right, left_tracks, right_tracks):
    if abs(left.capture_s-right.capture_s) > .075:
        return [], {"pair_rejected":"capture_skew_over_75ms"}
    counts = dict(gated=0, ambiguous=0)
    if not left_tracks or not right_tracks:
        return [],counts
    costs = np.full((len(left_tracks),len(right_tracks)),1e6)
    candidates = {}
    for i,a in enumerate(left_tracks):
        for j,b in enumerate(right_tracks):
            if a["category"] != b["category"] or not a["valid"] or not b["valid"]:
                continue
            signatures = [x["hist"] for x in (a,b)]
            if any(x is None for x in signatures):
                continue
            color_distance = math.sqrt(max(0.,1.-float(np.dot(*signatures))))
            if color_distance > .85:
                continue
            boxes = np.asarray([a["xyxy"],b["xyxy"]])
            centers = (boxes[:,:2]+boxes[:,2:])*.5
            point = triangulate(left,right,*centers)
            if point is None:
                continue
            xyz, ray_gap, angle = point
            if max(np.linalg.norm(np.asarray(t["xy_m"])-xyz[:2]) for t in (a,b)) > 10.:
                continue
            reprojection = [v.reproject(xyz) for v in (left,right)]
            if any(uv is None for uv in reprojection):
                continue
            normalized = np.linalg.norm(np.asarray(reprojection)-centers,axis=1) / np.maximum(
                4.,.2*(boxes[:,3]-boxes[:,1]))
            if max(normalized) > 1.:
                continue
            costs[i,j] = normalized.sum()+color_distance
            candidates[i,j] = dict(left=i,right=j,track_ids=[a["track_id"],b["track_id"]],
                xyz_m=xyz.tolist(),ray_gap_m=ray_gap,ray_angle_deg=angle,
                normalized_reprojection=normalized.tolist(),color_distance=color_distance,cost=float(costs[i,j]))
    selected = []
    ii,jj = linear_sum_assignment(costs)
    counts["gated"] = len(candidates)
    for i,j in zip(ii,jj):
        if (i,j) not in candidates:
            continue
        competing = [*np.delete(costs[i],j), *np.delete(costs[:,j],i)]
        if competing and min(competing) - costs[i,j] < .10:
            counts["ambiguous"] += 1
            continue
        selected.append(candidates[i,j])
    return selected,counts


def local_ground_plane(lidar_to_world, height_m):
    if not np.isfinite(height_m) or height_m <= 0:
        raise ValueError("invalid_vehicle_lidar_height")
    return np.linalg.solve(np.asarray(lidar_to_world).T,[0.,0.,1.,height_m])
