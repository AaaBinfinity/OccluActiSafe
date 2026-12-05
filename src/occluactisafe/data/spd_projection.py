"""SPD 原始相机标定及只用拟合序列 RGB/自车位姿估计的局部路面。"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from occluactisafe.data.adapters.spd import resolve_index_path
from occluactisafe.perception.calibration import fit_homography
from occluactisafe.perception.projection import GroundProjection, project_fixed, project_mobile


VEHICLE = "vehicle-side"
ROADSIDE = "infrastructure-side"


def transform(document):
    value = document.get("transform", document)
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(value["rotation"], dtype=float).reshape(3, 3)
    matrix[:3, 3] = np.asarray(value["translation"], dtype=float).reshape(3)
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) <= 0:
        raise ValueError("invalid_spd_extrinsics")
    return matrix


class SPDGeometry:
    """在线接口只允许源端数据索引、内外参、地图及指定拟合帧 RGB。"""

    def __init__(self, dataset_root):
        self.root = Path(dataset_root)
        self.base = self.root / "V2X-Seq-SPD"
        self.digests = {}
        self.rows = {}
        self.pose_samples = defaultdict(list)
        self.road_calibrations = {}
        self.road_audit = {}
        self.planes = {}
        for side in (VEHICLE, ROADSIDE):
            for row in self.document(self.base / side / "data_info.json"):
                fid, seq = row["frame_id"], row["sequence_id"]
                key = (side, seq, fid)
                if key in self.rows:
                    raise ValueError("duplicate_official_frame")
                self.rows[key] = row
                if side == VEHICLE:
                    self.pose_samples[seq].append((int(row["pointcloud_timestamp"]), fid))
        for rows in self.pose_samples.values():
            rows.sort()

    def document(self, path):
        path = Path(path)
        data = path.read_bytes()
        self.digests[path.relative_to(self.root).as_posix()] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    @lru_cache(maxsize=2048)
    def camera(self, side, seq, fid):
        row = self.rows[side, seq, fid]

        def read(key):
            path, _ = resolve_index_path(self.root, side, row[key], kind="metadata")
            if path is None:
                raise FileNotFoundError(row[key])
            return self.document(path)

        intrinsic = read("calib_camera_intrinsic_path")
        k = np.array(intrinsic["cam_K"], dtype=float).reshape(3, 3)
        d = np.array(intrinsic["cam_D"], dtype=float)
        if side == VEHICLE:
            lidar_camera = transform(read("calib_lidar_to_camera_path"))
            lidar_world = transform(read("calib_novatel_to_world_path")) @ transform(
                read("calib_lidar_to_novatel_path"))
        else:
            lidar_camera = transform(read("calib_virtuallidar_to_camera_path"))
            lidar_world = transform(read("calib_virtuallidar_to_world_path"))
        return k, d, lidar_world @ np.linalg.inv(lidar_camera), lidar_world

    def capture_pose(self, seq, fid):
        """点云帧的定位作为异步姿态源，只取图像时刻之前同一序列的两次定位。"""
        us = int(self.rows[VEHICLE, seq, fid]["image_timestamp"])
        samples = self.pose_samples[seq]
        end = bisect_right(samples, (us, "\uffff"))
        if not end:
            raise ValueError("no_past_pose")
        tb, fb = samples[end - 1]
        current = self.camera(VEHICLE, seq, fb)[2]
        used = [(fb, tb)]
        if tb == us:
            return current, used
        if end < 2 or us - tb > 150_000:
            raise ValueError("capture_pose_support_unavailable")
        ta, fa = samples[end - 2]
        if not 0 < tb - ta <= 200_000:
            raise ValueError("capture_pose_support_gap")
        previous = self.camera(VEHICLE, seq, fa)[2]
        ratio = (us - tb) / (tb - ta)
        capture = current.copy()
        capture[:3, 3] += ratio * (current[:3, 3] - previous[:3, 3])
        ra, rb = Rotation.from_matrix(previous[:3, :3]), Rotation.from_matrix(current[:3, :3])
        capture[:3, :3] = (rb * Rotation.from_rotvec((ra.inv()*rb).as_rotvec()*ratio)).as_matrix()
        return capture, [(fa, ta), *used]

    def _source_image(self, seq, fid):
        row = self.rows[VEHICLE, seq, fid]
        path, _ = resolve_index_path(self.root, VEHICLE, row["image_path"], kind="image")
        if path is None:
            raise FileNotFoundError(row["image_path"])
        raw = path.read_bytes()
        self.digests[path.relative_to(self.root).as_posix()] = hashlib.sha256(raw).hexdigest()
        gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("unreadable_calibration_rgb")
        return gray

    def road_features(self, seq, fa, fb):
        """前下方图像的双向光流，三角定位，拒绝回视/重投影不符的观测。"""
        a, _ = self.capture_pose(seq, fa)
        b, _ = self.capture_pose(seq, fb)
        baseline = np.linalg.norm(a[:3, 3]-b[:3, 3])
        if not 0.5 <= baseline <= 5:
            raise ValueError("insufficient_or_excessive_baseline")
        ia, ib = self._source_image(seq, fa), self._source_image(seq, fb)
        h, w = ia.shape
        mask = np.zeros_like(ia)
        # 本车相机约从图高的 70% 起可见车顶行李架；静止在本车上的纹理不可用于三角化。
        mask[int(.58*h):int(.70*h), int(.12*w):int(.88*w)] = 255
        p = cv2.goodFeaturesToTrack(ia, 160, .005, 8, mask=mask)
        if p is None:
            return np.empty((0, 3))
        q, ok1, _ = cv2.calcOpticalFlowPyrLK(ia, ib, p, None)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(ib, ia, q, None)
        mask = (ok1.ravel() == 1) & (ok2.ravel() == 1)
        mask &= np.linalg.norm(p-back, axis=2).ravel() < .75
        if mask.sum() < 4:
            return np.empty((0, 3))
        ka, da = self.camera(VEHICLE, seq, fa)[:2]
        kb, db = self.camera(VEHICLE, seq, fb)[:2]
        pa = cv2.undistortPoints(p[mask].astype(float), ka, da).reshape(-1, 2)
        pb = cv2.undistortPoints(q[mask].astype(float), kb, db).reshape(-1, 2)
        b_from_a = np.linalg.inv(b) @ a
        pts = cv2.triangulatePoints(np.eye(3, 4), b_from_a[:3], pa.T, pb.T).T
        valid = np.abs(pts[:, 3]) > 1e-8
        pts = pts[valid] / pts[valid, 3:4]
        second = pts @ b_from_a.T
        mask = (pts[:, 2] > 2) & (pts[:, 2] < 40) & (second[:, 2] > 1)
        mask &= np.linalg.norm(pts[:, :2]/pts[:, 2:3] - pa[valid], axis=1)*ka[0, 0] < 1.5
        mask &= np.linalg.norm(second[:, :2]/second[:, 2:3] - pb[valid], axis=1)*kb[0, 0] < 1.5
        world = (pts[mask] @ a.T)[:, :3]
        height = a[2, 3]-world[:, 2]
        return world[(height > .5) & (height < 4.)]

    def fit_road_planes(self, split):
        """每个路口只在冻结拟合序列采样；独立双帧对保留用于校验。"""
        fit_frames = defaultdict(list)
        for key in split["train_keys"]:
            if key.startswith("spd_vehicle-side_"):
                _, _, seq, fid = key.split("_")
                fit_frames[seq].append(fid)
        audit = {}
        for site, groups in split["sites"].items():
            train, checks, pair_rows = [], [], []
            fit_sequences = {episode.rsplit("-", 1)[1] for episode in groups["fit_episodes"]}
            if fit_sequences.intersection(x.rsplit("-", 1)[1] for x in groups["dev_episodes"]):
                raise ValueError("development_episode_used_in_calibration")
            for seq in sorted(fit_sequences):
                frames = sorted(fit_frames[seq])
                used_frames = set()
                for start in np.linspace(0, max(0,len(frames)-12), min(15,len(frames)//4), dtype=int):
                    fa = frames[start]
                    end = bisect_right(frames, f"{int(fa)+4:06}")
                    if end >= len(frames):
                        continue
                    fb = frames[end]
                    entry = {"sequence":seq, "first":fa, "second":fb}
                    pair_rows.append(entry)
                    if used_frames.intersection((fa,fb)):
                        entry["reason"] = "calibration_rgb_already_used"
                        continue
                    if int(fb)-int(fa) > 12:
                        entry["reason"] = "calibration_frame_gap"
                        continue
                    try:
                        pts = self.road_features(seq, fa, fb)
                    except ValueError as exc:
                        entry["reason"] = str(exc)
                        continue
                    entry["triangulated"] = len(pts)
                    if len(pts) < 8:
                        continue
                    # 同一小块路面只贡献一个中位点，以免纹理丰富的单帧支配拟合。
                    median_z = np.median(pts[:, 2])
                    local = pts[np.abs(pts[:, 2] - median_z) <= .25]
                    if len(local) < 8 or len(local)*2 < len(pts):
                        continue
                    xyz = np.median(local, axis=0)
                    validation = (len(train)+len(checks)) % 4 == 3
                    used_frames.update((fa,fb))
                    (checks if validation else train).append(xyz)
                    entry.update(split="check" if validation else "fit", world_xyz_m=xyz.tolist(),
                                 retained_features=len(local))
            audit[site] = {"pairs":pair_rows, "fit_pairs":len(train), "check_pairs":len(checks)}
            if len(train) < 3 or not checks:
                audit[site]["reason"] = "insufficient_triangulated_road_support"
                continue
            # 2D 地图不提供路面高度。采用当地水平路面中位高程；保留坡度/标定误差。
            z = float(np.median(np.asarray(train)[:, 2]))
            residual = (np.asarray(checks)[:, 2]-z).tolist()
            self.planes[site] = (0., 0., 1., -z)
            audit[site].update(ground_plane=list(self.planes[site]), held_out_vertical_residual_m=residual)
        return audit

    @lru_cache(maxsize=8)
    def lane_points(self, site):
        lanes = self.document(self.base / "maps" / f"{site}.json")["LANE"]
        points = {tuple(map(float, xy.strip("()").split(","))) for lane in lanes.values()
                  for xy in lane["centerline"]}
        return np.array(sorted(points))

    def roadside_calibration(self, site, k, camera_to_world, width, height):
        # SPD 每帧都有独立的文件；外参数值改变时重新计算，不能按视角名复用。
        fingerprint = hashlib.sha256(k.tobytes()+camera_to_world.tobytes()).hexdigest()
        key = (site, fingerprint)
        if key not in self.road_calibrations:
            xy = self.lane_points(site)
            xy = xy[np.linalg.norm(xy-camera_to_world[:2, 3], axis=1) <= 160]
            world = np.column_stack((xy, np.full(len(xy), -self.planes[site][3]), np.ones(len(xy))))
            camera = world @ np.linalg.inv(camera_to_world).T
            xy, camera = xy[camera[:, 2] > 1], camera[camera[:, 2] > 1]
            pixel = camera[:, :3] @ k.T
            pixel = pixel[:, :2] / pixel[:, 2:3]
            inside = ((pixel >= 0) & (pixel < [width,height])).all(axis=1)
            xy, pixel = xy[inside], pixel[inside]
            stride = max(1, len(xy)//300)
            xy, pixel = xy[::stride], pixel[::stride]
            validation = np.arange(len(xy))%5 == 0
            h = fit_homography(pixel[~validation], xy[~validation], validation_image_xy=pixel[validation],
                               validation_ground_xy=xy[validation], threshold_m=.3)
            self.road_calibrations[key] = h
            self.road_audit[f"{site}/{fingerprint}"] = {
                "K":k.tolist(), "camera_to_world":camera_to_world.tolist(), "control_map_xy_m":xy.tolist(),
                "derived_undistorted_uv":pixel.tolist(), "control_is_validation":validation.tolist(),
                "fit_inlier_mask":h.inlier_mask.tolist(), "H":h.matrix.tolist(),
                "heldout_model_internal_residual_m":h.validation_errors_m.tolist(),
                "interpretation":"由实图估计的平面、地图采样点及发布内外参推导像素；模型内部校验非独立测量误差。"}
        return self.road_calibrations[key], fingerprint

    def projector(self, site, side, seq, fid, width, height):
        k, d, pose, lidar_world = self.camera(side, seq, fid)
        row = self.rows[side, seq, fid]
        us = int(row["image_timestamp"])
        evidence = {"side":side, "sequence":seq, "frame":fid, "capture_us":us,
                    "pointcloud_us":int(row["pointcloud_timestamp"]), "pose_source_times":[],
                    "camera_K":k.tolist(), "camera_D":d.tolist(), "nominal_lidar_to_world":lidar_world.tolist()}
        try:
            if site not in self.planes:
                raise ValueError("missing_independent_road_plane")
            if side == VEHICLE:
                pose, samples = self.capture_pose(seq, fid)
                evidence.update(pose_source_times=samples, estimated_capture_camera_to_world=pose.tolist())
                engine = partial(project_mobile, intrinsics=k, camera_to_world=pose, ground_plane=self.planes[site],
                                 capture_time_s=us/1e6, pose_time_s=us/1e6)
            else:
                h, fingerprint = self.roadside_calibration(site, k, pose, width, height)
                evidence["fixed_calibration_sha256"] = fingerprint
                engine = partial(project_fixed, matrix=h)
        except (ValueError, np.linalg.LinAlgError) as exc:
            evidence["reason"] = str(exc)
            invalid = GroundProjection(False, str(exc), None, None)
            return lambda uv: invalid, evidence

        def project(uv):
            rectified = cv2.undistortPoints(np.asarray(uv,dtype=float).reshape(1,1,2), k, d, P=k)
            return engine(rectified.reshape(2))

        return project, evidence
