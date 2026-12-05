"""用已知路口的选择序列标定粗类框到地面中心的尺度，不使用线上目标标签。"""
from dataclasses import dataclass

import numpy as np

from .projection import bottom_contact


SITES = ("yizhuang06", "yizhuang09", "yizhuang10", "yizhuang13")
TARGETS = ("log_depth_times_angular_height", "horizontal_offset_box_width",
           "vertical_offset_box_height")
FEATURES = ("is_vehicle", "normalized_bottom_u", "normalized_bottom_v", "log_angular_width",
            "log_angular_height", "aspect_ratio", "fx_over_width", "fy_over_height",
            "camera_elevation_m", "right_axis_up", "down_axis_up", "forward_axis_up", *SITES)
PARAMETERS = dict(n_estimators=96, max_depth=16, min_samples_leaf=8, max_features=1.0,
                  bootstrap=False, criterion="squared_error", random_state=17, n_jobs=2)


@dataclass(frozen=True)
class BoxMeasurement:
    features: np.ndarray
    u: float
    v: float
    width: float
    height: float
    fy: float


def measure(xyxy, size, category, site, k, pose):
    if pose is None:
        raise ValueError("missing_capture_pose")
    if site not in SITES or category not in ("vehicle", "vulnerable_road_user"):
        raise ValueError("unsupported_site_or_coarse_class")
    cols, rows = size
    u, v = bottom_contact(xyxy, cols, rows)
    w, h = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
    fx, fy = k[0, 0], k[1, 1]
    ray = np.linalg.solve(k, [u, v, 1.])
    x = np.array([category == "vehicle", ray[0]/ray[2], ray[1]/ray[2], np.log(w/fx),
                  np.log(h/fy), w/h, fx/cols, fy/rows, pose[2, 3], *pose[2, :3],
                  *(site == name for name in SITES)], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("invalid_camera_or_box")
    return BoxMeasurement(x, u, v, w, h, fy)


def encode_target(box, k, camera_xyz):
    """相机快门时刻标注的底面中心，已从发布的 LiDAR 坐标系转入光学系。"""
    x, y, z = camera_xyz
    if not np.isfinite(camera_xyz).all() or z <= 0:
        raise ValueError("undefined_forward_depth")
    p = k @ [x, y, z]
    return [np.log(z*box.height/box.fy), (p[0]/p[2]-box.u)/box.width,
            (p[1]/p[2]-box.v)/box.height]


def decode_center(box, k, pose, estimate):
    scale, du, dv = estimate
    u, v = box.u + du*box.width, box.v + dv*box.height
    depth = np.exp(scale)*box.fy/box.height
    ray = np.linalg.solve(k, [u, v, 1.])
    camera = (depth / ray[2])*ray
    world = pose[:3, :3] @ camera + pose[:3, 3]
    if not np.isfinite(world).all() or not np.isfinite(depth) or depth <= 0:
        raise ValueError("invalid_regressed_center")
    return dict(xy_m=world[:2].tolist(), optical_depth_m=float(depth), center_uv=[float(u),float(v)])


def fit_forest(features, targets):
    from sklearn.ensemble import ExtraTreesRegressor

    model = ExtraTreesRegressor(**PARAMETERS)
    model.fit(features, targets)
    return model


def tree_progress(model, x, y):
    """按拟合键顺序等距抽样；逐树累加真实预测，只用于拟合诊断。"""
    step = max(1, int(np.ceil(len(x)/2048)))
    indices = np.arange(0, len(x), step)
    sample = x[indices]
    total = np.zeros_like(y[indices], dtype=np.float64)
    ledger = []
    for tree_count, tree in enumerate(model.estimators_, start=1):
        total += tree.predict(sample)
        rmse = np.sqrt(np.mean((total/tree_count - y[indices])**2, axis=0))
        ledger.append(dict(trees=tree_count, sample_count=len(indices), rmse=rmse.tolist()))
    return indices, ledger
