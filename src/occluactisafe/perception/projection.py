"""N18 图像接地点到项目米制地图。无效结果不携带位置或量测协方差。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .calibration import GroundCalibration


@dataclass(frozen=True)
class GroundProjection:
    valid: bool
    reason: str | None
    xy_m: tuple[float, float] | None
    covariance_m2: tuple[tuple[float, float], tuple[float, float]] | None


def _array(value, shape, reason):
    if value is None:
        raise ValueError(reason)
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(reason)
    return result


def bottom_contact(xyxy, width, height):
    """检测框底边中心近似可见接地点；触及底/侧图像边界的框无法确定接地点。"""
    x1, y1, x2, y2 = _array(xyxy, (4,), "invalid_box")
    if not (math.isfinite(width) and math.isfinite(height)
            and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("invalid_box")
    if x1 <= 0 or x2 >= width - 1 or y2 >= height - 1:
        raise ValueError("truncated_contact")
    return float((x1 + x2) / 2), float(y2)


def _measurement(point, jacobian, pixel_sigma_px, ground_sigma_m, calibration_error=0.):
    """像素各向同性噪声通过局部梯度传播，附加地面/接地点误差及独立标定残差。"""
    if not (math.isfinite(pixel_sigma_px) and pixel_sigma_px > 0.
            and math.isfinite(ground_sigma_m) and ground_sigma_m >= 0.):
        raise ValueError("invalid_projection_uncertainty")
    covariance = ((pixel_sigma_px**2) * (jacobian @ jacobian.T)
                  + np.eye(2) * ground_sigma_m**2 + calibration_error)
    if not np.isfinite(point).all() or not np.isfinite(covariance).all():
        raise ValueError("nonfinite_ground_measurement")
    return GroundProjection(True, None, tuple(map(float, point[:2])),
                            tuple(tuple(map(float, row)) for row in covariance))


def project_fixed(pixel_xy, matrix, *, pixel_sigma_px=1., ground_sigma_m=0.5):
    """使用固定路侧标定。正式观测传 GroundCalibration 以检查有效区和传播校验残差。

    裸 3×3 矩阵支持已知解析单应性数值核对，不包含实测校验点或标定适用区。
    ground_sigma_m 为米制参考点/地面模型误差的显式假设。
    """
    try:
        pixel = _array(pixel_xy, (2,), "invalid_pixel")
        calibration_error = 0.
        if isinstance(matrix, GroundCalibration):
            if cv2.pointPolygonTest(matrix.hull_image_xy, tuple(map(float, pixel)), False) < 0:
                raise ValueError("outside_calibrated_region")
            calibration_error = matrix.validation_second_moment_m2
            homography = matrix.matrix
        else:
            homography = _array(matrix, (3, 3), "invalid_homography")
            if np.linalg.matrix_rank(homography) < 3:
                raise ValueError("singular_homography")
        uv1 = np.r_[pixel, 1.]
        mapped = homography @ uv1
        if abs(mapped[2]) <= 1e-12 * (np.abs(homography[2]) @ np.abs(uv1)):
            raise ValueError("homography_horizon")
        xy = mapped[:2] / mapped[2]
        jacobian = (homography[:2, :2] - np.outer(xy, homography[2, :2])) / mapped[2]
        return _measurement(xy, jacobian, pixel_sigma_px, ground_sigma_m, calibration_error)
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        return GroundProjection(False, str(exc), None, None)


def _intersection(center, direction, ground_plane):
    plane = _array(ground_plane, (4,), "invalid_ground_plane")
    normal = plane[:3]
    normal_length = np.linalg.norm(normal)
    if normal_length == 0. or abs(normal[2]) <= 1e-12*normal_length:
        raise ValueError("invalid_ground_plane")
    dot = normal @ direction
    if abs(dot) <= 1e-8 * normal_length * np.linalg.norm(direction):
        raise ValueError("ray_parallel_to_ground")
    distance = -(normal @ center + plane[3]) / dot
    if distance <= 0.:
        raise ValueError("ground_behind_camera")
    return center + distance * direction, distance, normal / dot


def ray_ground_intersection(center, direction, ground_plane=(0., 0., 1., 0.)):
    """给定地图系三维射线与局部平面，返回交点 XYZ（米）；失效抛出原因。"""
    origin = _array(center, (3,), "invalid_camera_center")
    ray = _array(direction, (3,), "invalid_ray")
    point, _, _ = _intersection(origin, ray, ground_plane)
    return tuple(map(float, point))


def project_mobile(pixel_xy, intrinsics, camera_to_world, ground_plane, *,
                   capture_time_s, pose_time_s, pixel_sigma_px=1., ground_sigma_m=0.5):
    """仅接受与采集时刻绑定的光学位姿、已矫正像素和同一地图系的局部地面。

    地面及接地点误差由调用方给出米制一轴标准差；默认 0.5 m 为模型假设。
    """
    try:
        if not (math.isfinite(capture_time_s) and math.isfinite(pose_time_s)
                and capture_time_s == pose_time_s):
            raise ValueError("capture_pose_time_mismatch")
        pixel = _array(pixel_xy, (2,), "invalid_pixel")
        camera = _array(intrinsics, (3, 3), "invalid_intrinsics")
        if (min(camera[0, 0], camera[1, 1]) <= 0.
                or not np.allclose(camera[2], (0., 0., 1.), rtol=0., atol=1e-10)
                or abs(camera[1, 0]) > 1e-10):
            raise ValueError("invalid_intrinsics")
        pose = _array(camera_to_world, (4, 4), "invalid_camera_pose")
        rotation = pose[:3, :3]
        if (not np.allclose(pose[3], (0., 0., 0., 1.), rtol=0., atol=1e-8)
                or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-4)
                or np.linalg.det(rotation) <= 0.):
            raise ValueError("invalid_camera_pose")
        ray_basis = rotation @ np.linalg.inv(camera)
        direction = ray_basis @ np.r_[pixel, 1.]
        point, distance, normal_over_dot = _intersection(pose[:3, 3], direction, ground_plane)
        # 微分 λd；斜面和近地平线时 λ 对像素坐标的变化也必须计入。
        basis = ray_basis[:, :2]
        jacobian = distance * (basis - np.outer(direction, normal_over_dot @ basis))
        return _measurement(point, jacobian[:2], pixel_sigma_px, ground_sigma_m)
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        return GroundProjection(False, str(exc), None, None)
