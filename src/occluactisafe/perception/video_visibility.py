"""按采集时光学视锥核查局部地面网格。仅由内外参无法判定实际遮挡和空闲。"""
import math

import numpy as np


def _opening(inverse_k, first, second):
    rays = np.array([(*first, 1.), (*second, 1.)]) @ inverse_k.T
    cosine = np.dot(*rays) / np.prod(np.linalg.norm(rays, axis=1))
    return math.degrees(math.acos(float(np.clip(cosine, -1., 1.))))


def visibility_audit(k, camera_to_world, width, height, plane, *,
                     half_extent_m=60., resolution_m=2., published_affine=False):
    """计算地面格心在理想矫正图像内的面积采样，行/列沿地图 +Y/+X。

    审计范围是以相机位置为中心的正方形。每次按采集位姿重算。输出的每行区间
    均为 [row, start_col_inclusive, stop_col_exclusive]，可无损还原格心视锥。
    """
    if (not all(math.isfinite(v) and v > 0 for v in (half_extent_m, resolution_m))
            or not math.isclose(2*half_extent_m/resolution_m, round(2*half_extent_m/resolution_m),
                                rel_tol=0., abs_tol=1e-9)):
        raise ValueError("网格范围须能被分辨率整除")
    side = round(2*half_extent_m/resolution_m)
    if not 1 <= side <= 200:
        raise ValueError("网格每边至多 200 格")
    report = {"status": "invalid", "reason": None, "camera_model": "nominal_rectified_pinhole",
              "extrinsics_model": "published_affine" if published_affine else "rigid_camera_pose",
              "shape_rows_cols": [side, side], "resolution_m": resolution_m,
              "grid_bounds_xy_m": None, "grid_cells": side**2,
              "inside_image_ground_cells": None, "outside_image_ground_cells": None,
              "certified_free_cells": 0, "unknown_occupancy_cells": side**2,
              "evaluated_occluders": 0, "measured_occluded_cells": None,
              "horizontal_fov_deg": None, "vertical_fov_deg": None,
              "inside_image_row_runs": []}
    k = np.asarray(k, dtype=float)
    pose = np.asarray(camera_to_world, dtype=float)
    ground = np.asarray(plane, dtype=float)
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0
            or k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0.
            or not np.allclose(k[2], (0.,0.,1.), rtol=0., atol=1e-10)
            or abs(k[1,0]) > 1e-10):
        report["reason"] = "invalid_intrinsics_or_image"
        return report
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], (0.,0.,0.,1.), rtol=0., atol=1e-8)):
        report["reason"] = "invalid_capture_pose"
        return report
    rotation = pose[:3,:3]
    if (np.linalg.det(rotation) <= 0. or np.linalg.cond(rotation) > 1e8
            or (not published_affine and not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-4))):
        report["reason"] = "invalid_capture_rotation"
        return report
    center = pose[:3,3]
    xmin, ymin = center[:2] - half_extent_m
    xmax, ymax = center[:2] + half_extent_m
    report["grid_bounds_xy_m"] = list(map(float, (xmin, ymin, xmax, ymax)))
    if (ground.shape != (4,) or not np.isfinite(ground).all()
            or abs(ground[2]) <= 1e-12 * np.linalg.norm(ground[:3])):
        report["reason"] = "ground_plane_unavailable"
        return report

    offsets = (np.arange(side) + .5) * resolution_m
    x, y = np.meshgrid(xmin + offsets, ymin + offsets)
    z = -(ground[0]*x + ground[1]*y + ground[3]) / ground[2]
    camera = (np.stack((x, y, z), axis=-1) - center) @ np.linalg.inv(rotation).T
    homogeneous = camera @ k.T
    depth = homogeneous[:,:,2]
    # 先判断正深度，再在齐次域判边界，避免近地平线或相机本点的除零。
    inside = ((depth > 0.) & (homogeneous[:,:,0] >= 0.) & (homogeneous[:,:,0] < width*depth)
              & (homogeneous[:,:,1] >= 0.) & (homogeneous[:,:,1] < height*depth))
    starts = inside & ~np.pad(inside[:,:-1], ((0,0), (1,0)))
    ends = inside & ~np.pad(inside[:,1:], ((0,0), (0,1)))
    rows, first_cols = np.where(starts)
    last_cols = np.where(ends)[1]
    inv = np.linalg.inv(k)
    count = int(inside.sum())
    report.update(status="ok", inside_image_ground_cells=count, outside_image_ground_cells=side**2-count,
                  horizontal_fov_deg=_opening(inv, (0.,k[1,2]), (width,k[1,2])),
                  vertical_fov_deg=_opening(inv, (k[0,2],0.), (k[0,2],height)),
                  inside_image_row_runs=np.column_stack((rows, first_cols, last_cols+1)).tolist())
    return report
