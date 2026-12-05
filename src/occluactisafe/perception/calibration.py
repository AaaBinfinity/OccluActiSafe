"""固定相机地面标定与 CARLA 光学坐标约定。标定点均指静态地面控制点。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GroundCalibration:
    matrix: np.ndarray
    inlier_mask: np.ndarray
    hull_image_xy: np.ndarray
    validation_errors_m: np.ndarray
    validation_second_moment_m2: np.ndarray


def _correspondences(image_xy, ground_xy, minimum):
    image = np.asarray(image_xy, dtype=np.float64)
    ground = np.asarray(ground_xy, dtype=np.float64)
    if image.ndim != 2 or image.shape[1] != 2 or image.shape != ground.shape:
        raise ValueError("correspondences_require_paired_xy")
    if len(image) < minimum or not np.isfinite(image).all() or not np.isfinite(ground).all():
        raise ValueError("insufficient_or_nonfinite_correspondences")
    if any(len(np.unique(points, axis=0)) != len(points) for points in (image, ground)):
        raise ValueError("duplicate_control_point")
    return image, ground


def _normalize_points(points):
    center = points.mean(axis=0)
    centered = points - center
    if np.linalg.matrix_rank(centered) < 2:
        raise ValueError("collinear_control_points")
    scale = np.sqrt(2.) / np.linalg.norm(centered, axis=1).mean()
    transform = np.array([[scale, 0., -scale*center[0]],
                          [0., scale, -scale*center[1]], [0., 0., 1.]])
    return centered * scale, transform


def _normalized_dlt(image, ground):
    src, source_transform = _normalize_points(image)
    dst, target_transform = _normalize_points(ground)
    points = np.column_stack((src, np.ones(len(src))))
    system = np.zeros((2*len(src), 9))
    system[0::2, :3] = points
    system[1::2, 3:6] = points
    system[0::2, 6:] = -dst[:, 0, None]*points
    system[1::2, 6:] = -dst[:, 1, None]*points
    # 四组点构成 8×9 矩阵，必须保留其第九个右奇异向量。
    _, singular, right = np.linalg.svd(system, full_matrices=len(system) < 9)
    if singular[7] <= singular[0]*max(system.shape)*np.finfo(float).eps:
        raise ValueError("degenerate_homography")
    normalized = right[-1].reshape(3, 3)
    if np.linalg.matrix_rank(normalized) != 3:
        raise ValueError("singular_homography")
    matrix = np.linalg.solve(target_transform, normalized @ source_transform)
    scale = matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else np.linalg.norm(matrix)
    return matrix / scale


def _map_points(matrix, xy):
    homogeneous = np.column_stack((xy, np.ones(len(xy))))
    mapped = homogeneous @ matrix.T
    limit = 1e-12 * (np.abs(homogeneous) @ np.abs(matrix[2]))
    valid = np.abs(mapped[:, 2]) > limit
    result = np.full((len(xy), 2), np.nan)
    result[valid] = mapped[valid, :2] / mapped[valid, 2, None]
    return result


def fit_homography(image_xy, ground_xy, *, validation_image_xy, validation_ground_xy,
                   threshold_m=0.30, min_inliers=4, max_trials=512, seed=17):
    """在米制平面内 RANSAC，内点用归一化 DLT 重估；校验点不参与选模。"""
    if not np.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError("invalid_ransac_threshold_m")
    if not isinstance(min_inliers, int) or min_inliers < 4:
        raise ValueError("invalid_minimum_inlier_count")
    if not isinstance(max_trials, int) or max_trials < 1:
        raise ValueError("invalid_ransac_trials")
    image, ground = _correspondences(image_xy, ground_xy, min_inliers)
    checks, targets = _correspondences(validation_image_xy, validation_ground_xy, 1)
    for controls, holdout in ((image, checks), (ground, targets)):
        if set(map(tuple, controls)).intersection(map(tuple, holdout)):
            raise ValueError("validation_control_overlap")

    # 先平移/缩放，避免地图库的大坐标在 OpenCV 内部单精度转换时损失厘米量级。
    src, _ = _normalize_points(image)
    dst, target_transform = _normalize_points(ground)
    order = np.random.default_rng(seed).permutation(len(image))
    hypothesis, mask = cv2.findHomography(src[order], dst[order], cv2.RANSAC,
                                          threshold_m * target_transform[0, 0],
                                          maxIters=max_trials)
    if hypothesis is None or mask is None:
        raise ValueError("insufficient_ransac_inliers")
    inliers = np.zeros(len(image), dtype=bool)
    inliers[order] = mask.ravel().astype(bool)
    while inliers.sum() >= min_inliers:
        matrix = _normalized_dlt(image[inliers], ground[inliers])
        residuals = np.linalg.norm(_map_points(matrix, image) - ground, axis=1)
        retained = inliers & (residuals <= threshold_m)
        if np.array_equal(retained, inliers):
            break
        inliers = retained
    else:
        raise ValueError("insufficient_ransac_inliers")
    delta = _map_points(matrix, checks) - targets
    if not np.isfinite(delta).all():
        raise ValueError("invalid_validation_projection")
    hull = cv2.convexHull(image[inliers].astype(np.float32))
    return GroundCalibration(matrix, inliers, hull, np.linalg.norm(delta, axis=1),
                             delta.T @ delta / len(delta))


def carla_camera_to_project(sensor_to_world_ue):
    """将采集时 CARLA UE 传感器矩阵变为针孔右/下/前到项目地图前/左/上的变换。"""
    matrix = np.asarray(sensor_to_world_ue, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("invalid_carla_transform")
    optical_to_ue = np.array([[0., 0., 1., 0.], [1., 0., 0., 0.],
                              [0., -1., 0., 0.], [0., 0., 0., 1.]])
    return np.diag([1., -1., 1., 1.]) @ matrix @ optical_to_ue
