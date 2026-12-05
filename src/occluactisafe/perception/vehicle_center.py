"""地面约束三维长方体重投影；输入不含目标身份、真值外形或朝向。"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class BoxView:
    xyxy: tuple
    optical_from_project: np.ndarray
    intrinsics: np.ndarray


def corners(center, dims, yaw, plane):
    length, width, height = dims
    direction = np.array([math.cos(yaw),math.sin(yaw)])
    left = np.array([-direction[1],direction[0]])
    unit = np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    xy = center + unit[:, :1]*(length/2)*direction + unit[:, 1:]*(width/2)*left
    z = -(xy @ plane[:2] + plane[3])/plane[2]
    base = np.column_stack((xy, z))
    return np.vstack((base, base + [0.,0.,height]))


def projected_edges(points, view):
    optical = points @ view.optical_from_project[:3,:3].T + view.optical_from_project[:3,3]
    if np.any(optical[:,2] <= .05):
        return None
    p = optical @ view.intrinsics.T
    uv = p[:, :2]/p[:,2,None]
    return np.r_[uv.min(axis=0), uv.max(axis=0)]


def estimate_center(views, initial_xy, plane, lane_segments, templates):
    """单源或同步双源。每侧四条边按定位尺度归一化，输出米制中心与候选的不确定性。"""
    origin = np.asarray(initial_xy,dtype=float)
    plane = np.asarray(plane,dtype=float)
    lanes = np.asarray(lane_segments,dtype=float)
    if (not views or origin.shape != (2,) or plane.shape != (4,) or abs(plane[2]) < 1e-8
            or lanes.ndim != 2 or lanes.shape[1] != 4 or not len(lanes)
            or not all(np.isfinite(a).all() for a in (origin,plane,lanes))):
        raise ValueError("无有效静态地面或方向输入")
    lane = lanes[np.argmin(np.linalg.norm(lanes[:,:2]-origin,axis=1))]
    if np.linalg.norm(lane[2:]) < .5:
        raise ValueError("无有效车道切向")
    yaw = math.atan2(lane[3],lane[2])
    observed, scales = [], []
    for view in views:
        box = np.asarray(view.xyxy,dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            raise ValueError("需要非退化的可见框")
        observed.append(box)
        scales.append(np.tile(np.maximum((box[2:]-box[:2])*.03,2.),2))
    candidates = []
    for template in templates:
        dims = np.asarray(template["lwh_m"],dtype=float)
        if dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0.):
            raise ValueError("非法车辆类别尺寸")
        for offset in (0.,-10.,10.):
            angle = yaw + math.radians(offset)
            def residual(xy):
                vertices = corners(xy,dims,angle,plane)
                out = []
                for view, box, scale in zip(views,observed,scales):
                    edges = projected_edges(vertices,view)
                    out.extend((edges-box)/scale if edges is not None else [1e4]*4)
                return np.asarray(out)
            span = np.linalg.norm(dims[:2])
            ans = least_squares(residual, origin, bounds=(origin-span,origin+span), loss="soft_l1",
                                max_nfev=50, xtol=1e-6, ftol=1e-6, gtol=1e-6)
            if not ans.success or np.max(np.abs(ans.fun)) >= 1e4 or np.linalg.matrix_rank(ans.jac) < 2:
                continue
            candidates.append(dict(template=template["id"], yaw_offset_deg=offset, yaw_rad=angle,
                                   lwh_m=dims.tolist(), xy_m=ans.x.tolist(), cost=float(ans.cost),
                                   normalized_edge_residuals=ans.fun.tolist(), pixels_cov_m2=
                                   np.linalg.pinv(ans.jac.T@ans.jac).tolist()))
    if not candidates:
        return dict(valid=False,reference_point="estimated_footprint_center",reason="no_feasible_cuboid",
                    xy_m=None,covariance_m2=None,candidates=[])
    best = min(candidates,key=lambda v:v["cost"])
    center = np.asarray(best["xy_m"])
    costs = np.array([r["cost"] for r in candidates])
    weights = np.exp(-(costs-costs.min()))
    weights /= weights.sum()
    deltas = np.asarray([r["xy_m"] for r in candidates])-center
    covariance = np.asarray(best["pixels_cov_m2"]) + (deltas.T*weights)@deltas + .25*np.eye(2)
    return dict(valid=True,reference_point="estimated_footprint_center",reason=None,xy_m=center.tolist(),
                covariance_m2=covariance.tolist(),selected={k:best[k] for k in ("template","yaw_offset_deg","yaw_rad","lwh_m","cost")},
                lane_sample=lane.tolist(), view_count=len(views), candidates=candidates)
