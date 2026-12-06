"""从 N04 合法历史和 PEK 静态路网组织 HiVT 图，监督由单独入口读取。"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROLES = ("train", "model_val")
ACTORS, LANES, STEPS, RADIUS_M = 9, 32, 50, 50.0
TURN_CODES = {"NONE": 0, "LEFT": 1, "RIGHT": 2, "UTURN": 3}
INPUT_LAYOUT = {
    "positions": ("float32", (ACTORS, STEPS, 2)),
    "observed": ("bool", (ACTORS, STEPS)),
    "target_origin": ("float64", (2,)),
    "lane_positions": ("float32", (LANES, 2)),
    "lane_vectors": ("float32", (LANES, 2)),
    "lane_mask": ("bool", (LANES,)),
    "is_intersections": ("uint8", (LANES,)),
    "turn_directions": ("uint8", (LANES,)),
    "traffic_controls": ("uint8", (LANES,)),
}


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_json(value):
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def rotation(yaw):
    """行向量从世界系转至 N04 AV 局部轴。"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def local_to_world(xy, pose):
    return np.asarray(xy) @ rotation(pose[2]).T + pose[:2]


def world_to_local(xy, pose):
    return (np.asarray(xy) - pose[:2]) @ rotation(pose[2])


class CityLanes:
    """保存 PEK 原始有向中心线、属性及 lane_id/段序号到来源文件的映射。"""
    def __init__(self, starts, vectors, attributes, lineage, sources, stats):
        self.starts = np.asarray(starts, dtype=np.float64).reshape(-1, 2)
        self.vectors = np.asarray(vectors, dtype=np.float64).reshape(-1, 2)
        self.attributes = np.asarray(attributes, dtype=np.uint8).reshape(-1, 3)
        if not len(self.starts) or not (len(self.starts) == len(self.vectors) == len(self.attributes)):
            raise ValueError("PEK 路段索引为空或形状冲突")
        if not np.isfinite(self.starts).all() or not np.isfinite(self.vectors).all():
            raise ValueError("地图存在非有限坐标")
        self.tree = cKDTree(self.starts)
        self.lineage, self.sources, self.stats = lineage, sources, stats

    @classmethod
    def read(cls, maps_root):
        maps = sorted(Path(maps_root).glob("yizhuang_hdmap*.json"),
                      key=lambda p: int(p.stem.removeprefix("yizhuang_hdmap")))
        if not maps:
            raise FileNotFoundError(f"缺少 TFD PEK 官方矢量地图：{maps_root}")
        return cls.from_files(maps)

    @classmethod
    def from_files(cls, maps):
        """使用显式、按发布顺序列出的地图文件，使同一选段算法也可用于单路口。"""
        maps = tuple(Path(path) for path in maps)
        by_id, sources = {}, {}
        total = 0
        for path in maps:
            raw = path.read_bytes()
            sources[path.name] = hashlib.sha256(raw).hexdigest()
            for lane_id, lane in json.loads(raw)["LANE"].items():
                total += 1
                by_id[lane_id] = (path.name, lane["centerline"], lane["is_intersection"],
                                  lane["turn_direction"], lane["has_traffic_control"])
        starts, vectors, attributes, lineage = [], [], [], []
        skipped = 0
        for lane_id in sorted(by_id):
            name, encoded, junction, turn, controlled = by_id[lane_id]
            if type(junction) is not bool or type(controlled) is not bool or turn not in TURN_CODES:
                raise ValueError(f"地图属性未知：{name}/{lane_id}")
            points = np.array([tuple(map(float, raw.strip("()").split(","))) for raw in encoded])
            if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
                raise ValueError(f"车道中心线不是有限 XY：{lane_id}")
            vector = np.diff(points, axis=0)
            valid = np.any(vector != 0, axis=1)
            ix = np.flatnonzero(valid)
            first = len(starts)
            starts.extend(points[:-1][valid])
            vectors.extend(vector[valid])
            attributes.extend([(junction, TURN_CODES[turn], controlled)] * len(ix))
            lineage.append({"map": name, "lane_id": lane_id, "start": first, "count": len(ix),
                            "raw_segment_indices": None if valid.all() else ix.tolist()})
            skipped += int((~valid).sum())
        stats = {"map_files": len(maps), "published_lane_occurrences": total,
                 "distinct_lane_ids": len(by_id), "duplicate_id_occurrences": total - len(by_id),
                 "nonzero_segments": len(starts), "zero_length_segments": skipped}
        return cls(starts, vectors, attributes, lineage, sources, stats)

    def segments(self, world_positions):
        # 对每个当前 actor 查询半径内最邻近段起点。轮流分配，主目标优先。
        # query_ball_point 枚举全部并用全局来源序号打破等距，避免 KDTree 边界并列不确定。
        candidates = self.tree.query_ball_point(world_positions, RADIUS_M)
        lists = []
        for point, items in zip(world_positions, candidates):
            ids = np.asarray(items, dtype=np.int64)
            distances = np.linalg.norm(self.starts[ids] - point, axis=1)
            lists.append(ids[np.lexsort((ids, distances))][:LANES])
        chosen = {}
        for depth in range(max(map(len, lists), default=0)):
            for ids in lists:
                if depth < len(ids):
                    chosen[int(ids[depth])] = None
                    if len(chosen) == LANES:
                        return np.fromiter(chosen, dtype=np.int64)
        return np.fromiter(chosen, dtype=np.int64)


def scene_inputs(history, observed, track_ids, target_id, pose, lanes):
    """输入限定为采集历史和静态路网；输出模型输入及可追溯的 actor/segment 原索引。"""
    xy = np.asarray(history, dtype=np.float64)
    mask = np.asarray(observed)
    pose = np.asarray(pose, dtype=np.float64)
    if xy.shape != (len(track_ids), STEPS, 2) or mask.shape != xy.shape[:2] or mask.dtype != bool:
        raise ValueError("历史轨迹必须带 50 步布尔掩码")
    if len(set(track_ids)) != len(track_ids) or pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError("轨迹身份或空间锚点不合法")
    if not np.isfinite(xy[mask]).all():
        raise ValueError("有效历史位置包含非有限值")
    target = track_ids.index(target_id)
    if not mask[target, -1]:
        raise ValueError("目标在决策时刻缺少位置")
    origin = xy[target, -1]
    visible = np.flatnonzero(mask[:, -1])
    distances = np.linalg.norm(xy[visible, -1] - origin, axis=1)
    in_range = (distances <= RADIUS_M) & (visible != target)
    candidates = visible[in_range]
    order = np.lexsort((np.asarray(track_ids)[candidates], distances[in_range]))
    chosen = np.r_[target, candidates[order][:ACTORS - 1]]
    inputs = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in INPUT_LAYOUT.items()}
    active = len(chosen)
    inputs["target_origin"] = origin.copy()
    inputs["observed"][:active] = mask[chosen]
    inputs["positions"][:active] = np.where(mask[chosen, :, None], xy[chosen] - origin, 0)
    indices = lanes.segments(local_to_world(xy[chosen, -1], pose))
    keep = len(indices)
    inputs["lane_mask"][:keep] = True
    inputs["lane_positions"][:keep] = world_to_local(lanes.starts[indices], pose) - origin
    inputs["lane_vectors"][:keep] = lanes.vectors[indices] @ rotation(pose[2])
    for col, key in enumerate(("is_intersections", "turn_directions", "traffic_controls")):
        inputs[key][:keep] = lanes.attributes[indices, col]
    return inputs, chosen, indices, len(candidates)


class HiVTData:
    """内存映射的场景历史和监督分开打开。索引使用冻结 N07 对象原序。"""
    def __init__(self, cache_root, role):
        self.root = Path(cache_root).resolve()
        if role not in ROLES:
            raise ValueError("N20 只读取训练集与模型验证集")
        self.manifest = json.loads((self.root / "manifest.json").read_bytes())
        self.cache_sha256 = self.manifest["data_sha256"]
        if self.manifest.get("status") != "completed" or digest_json(self.manifest["identity"]) != self.cache_sha256:
            raise ValueError("N20 缓存未完成或身份损坏")
        self.role = role
        directory = self.root / role
        self.keys = json.loads((directory / "keys.json").read_bytes())
        self._inputs = {k: np.load(directory / (k + ".npy"), mmap_mode="r") for k in INPUT_LAYOUT}
        self._labels = None
        for key, values in self._inputs.items():
            dtype, shape = INPUT_LAYOUT[key]
            if values.shape != (len(self.keys), *shape) or values.dtype != np.dtype(dtype):
                raise ValueError(f"缓存数组与对象清单不符：{key}")

    def __len__(self):
        return len(self.keys)

    def inputs(self, indices):
        return {key: array[indices] for key, array in self._inputs.items()}

    def labels(self, indices):
        if self._labels is None:
            self._labels = tuple(np.load(self.root / self.role / (key + ".npy"), mmap_mode="r")
                                 for key in ("truth", "future_mask"))
        return tuple(array[indices] for array in self._labels)
