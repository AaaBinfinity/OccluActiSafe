"""N20 TFD 图缓存准备；直接运行使用项目移动硬盘，不启动模型。"""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from occluactisafe.prediction.hivt_data import (ACTORS, LANES, ROLES, STEPS, RADIUS_M,
    INPUT_LAYOUT, TURN_CODES, CityLanes, HiVTData, digest_json, file_sha, scene_inputs)

FROZEN = {
    "n04/split_manifest.json": "cde5d65868b0d6a586eca85f3fc97c938116ed83bec479e2fe4848a0932a5c87",
    "n04/scaler.json": "db6486f4fe26f50885aec47e87a9134dc599b0777248db82c8cd3d4d30d1f7d7",
    "n07/data_identity.json": "68bb733590fc2694441b0ca1362210b61eac93ff364f9adb3cd5ec6f86d96295",
    "n07/input_inventory.jsonl": "e2a556402edb5a34f25386bab041dc00caef1e271470d12f8661ef8c4833feea",
    "n07/train_cache.npz": "ef196e552e10e2d5f70714a662945cd800e07759ef795d772dcca852620ecf43",
    "n07/model_val_cache.npz": "abfd44b1f229c640c21bfb91040035bb2bab94619d93f283d67c871918a69c77",
    "n07/train_targets.json": "fcab53cf22006bc008e6a638e550a70fad0d078c368d459f7b1dbe7b242b23fc",
    "n07/model_val_targets.json": "4b1022c7b863b7fc0286864cadae6eca52ff37ac5e122aacec5f83dbad7990b2",
}


def default_locations(root):
    nodes = root / "artifacts/节点资料"
    return (nodes / "N04_窗口预处理/01_最终结果/last_n04_fd47055e0f80407a87a0e05199e53a8a",
            nodes / "N07_GRU训练/01_最终结果/last_n07_fcb1259dedf24738a9265586e9f4df38",
            root / "V2X-Seq-TFD/maps",
            nodes / "N20_官方HiVT基线/02_运行产物/n20_tfd_input_20261206_v1")


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def current_input(path, row, key, expected):
    # 先实读并校验封存文件字节；全程无需打开 N04 的 .labels.npz。
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected["input_sha256"]:
        raise ValueError(f"N04 窗口 SHA 已变化：{path}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        if not (meta["input_hash"] == row["input_hash"] == expected["input_hash"]):
            raise ValueError(f"N04/N07 输入身份不一致：{path}")
        times = archive["history_times"]
        if not np.allclose(times, np.arange(-STEPS + 1, 1) * .1, atol=1e-9, rtol=0):
            raise ValueError(f"历史时域变化：{path}")
        if not meta["clock_domain"].endswith(":" + key["source_file"]):
            raise ValueError(f"N04 源时钟与场景不符：{path}")
        idx = meta["track_ids"].index(key["track_id"])
        observed = archive["observed_mask"]
        if not (archive["prediction_target_mask"][idx] and observed[idx].all()
                and archive["categories"][idx] == key["category"]):
            raise ValueError(f"目标类别、掩码或角色不符：{path}")
        positions = archive["features"][:, :, :2].copy()
        return positions, observed, meta["track_ids"], meta["anchor_pose"], meta["anchor_time"]


def buffered(pool, args, limit):
    tasks = deque()
    for item in args:
        tasks.append(pool.submit(current_input, *item))
        if len(tasks) >= limit:
            yield tasks.popleft().result()
    while tasks:
        yield tasks.popleft().result()


def prep_role(role, n04, n07, out, index, inventory, lanes, workers):
    target_path = n07 / f"{role}_targets.json"
    keys = json.loads(target_path.read_bytes())
    groups = {row["group_id"] for row in keys}
    directory = out / role
    directory.mkdir()
    (directory / "keys.json").write_bytes(target_path.read_bytes())
    arrays = {key: np.lib.format.open_memmap(directory / (key + ".npy"), mode="w+",
                dtype=dtype, shape=(len(keys), *shape)) for key, (dtype, shape) in INPUT_LAYOUT.items()}
    views, count_neighbors, count_lanes = Counter(), Counter(), Counter()
    capped_neighbors = 0
    retained_observations = 0
    seen_windows = set()
    def arguments():
        for key in keys:
            src = key["source_file"]
            row = index[src]
            expected = inventory[src]
            path = (n04 / row["sample_path"]).resolve()
            if not path.is_relative_to(n04.resolve()) or not (row["project_role"] == role == expected["role"]
                    and row["group_id"] == key["group_id"] and row["original_split"] == "train"):
                raise ValueError(f"物理分组、原始分割或路径冲突：{src}")
            yield path, row, key, expected

    with ThreadPoolExecutor(max_workers=workers) as pool, (directory / "逐对象上下文索引.jsonl").open("w", encoding="utf-8") as log:
        for i, (key, sample) in enumerate(zip(keys, buffered(pool, arguments(), workers * 2), strict=True)):
            xy, mask, track_ids, pose, anchor_s = sample
            inputs, chosen, segment, candidates = scene_inputs(xy, mask, track_ids, key["track_id"], pose, lanes)
            for name, value in inputs.items():
                arrays[name][i] = value
            src = key["source_file"]
            view = src.rsplit("/", 2)[0]
            views[view] += 1
            seen_windows.add(src)
            count_neighbors[len(chosen) - 1] += 1
            count_lanes[len(segment)] += 1
            capped_neighbors += candidates > ACTORS - 1
            retained_observations += int(inputs["observed"].sum())
            log.write(json.dumps({"index": i, "source_file": src, "group_id": key["group_id"],
                "track_id": key["track_id"], "actor_ids": [track_ids[j] for j in chosen],
                "anchor_time_s": anchor_s, "anchor_pose": pose, "candidate_neighbors": candidates,
                "lane_segment_indices": segment.tolist(), "input_hash": index[src]["input_hash"]},
                ensure_ascii=False, separators=(",", ":")) + "\n")
            if (i + 1) % 2000 == 0:
                print(f"N20 {role} {i + 1}/{len(keys)}", flush=True)
    for value in arrays.values():
        value.flush()
    # 真值独立导出，禁止其参与任何 actor/车道/变换的生成。
    with np.load(n07 / f"{role}_cache.npz", allow_pickle=False) as archive:
        if not np.array_equal(arrays["target_origin"], archive["anchor_position"]):
            raise ValueError("目标原点与 N07 同对象的米制原点不一致")
        truth, future_mask = archive["truth"], archive["future_mask"]
        if (truth.shape != (len(keys), STEPS, 2) or not np.isfinite(truth).all()
                or future_mask.dtype != bool or future_mask.shape != truth.shape[:2] or not future_mask.all()):
            raise ValueError("N07 同对象未来监督缺失或非有限")
        np.save(directory / "truth.npy", truth, allow_pickle=False)
        np.save(directory / "future_mask.npy", future_mask, allow_pickle=False)
    return {"targets": len(keys), "windows_with_eligible_target": len(seen_windows),
            "groups": len(groups), "views": dict(views), "retained_neighbor_count": dict(count_neighbors),
            "retained_lane_count": dict(count_lanes), "neighbor_cap_hit": capped_neighbors,
            "observed_actor_history_slots": retained_observations}, groups


def prepare(n04, n07, maps, out, workers):
    if not 1 <= workers <= 16:
        raise ValueError("并行窗口读取线程须在 1～16")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status_file = out / "数据准备状态.json"
    write_json(status_file, {"status": "running", "pid": os.getpid()})
    try:
        roots = {"n04": n04, "n07": n07}
        for relative, expected in FROZEN.items():
            prefix, name = relative.split("/", 1)
            if file_sha(roots[prefix] / name) != expected:
                raise ValueError(f"冻结输入 SHA 不符：{relative}")
        previous_identity = json.loads((n07 / "data_identity.json").read_bytes())
        inventory = {}
        for line in (n07 / "input_inventory.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            inventory[row["source_file"]] = row
        index, shards = {}, {}
        for shard in sorted((n04 / "samples").glob("*/index.jsonl")):
            raw = shard.read_bytes()
            shards[shard.relative_to(n04).as_posix()] = hashlib.sha256(raw).hexdigest()
            for line in raw.splitlines():
                row = json.loads(line)
                if row["project_role"] in ROLES and row["status"] == "written":
                    if row["source_file"] in index:
                        raise ValueError("N04 样本目录存在重复源")
                    index[row["source_file"]] = row
        if set(index) != set(inventory):
            raise ValueError("N04/N07 训练验证样本清单不一致")
        lanes = CityLanes.read(maps)
        if len(lanes.sources) != 28:
            raise ValueError("未取得登记的28张PEK地图")
        write_json(out / "静态路网逐车道来源.json", lanes.lineage)
        print(f"N20 PEK地图 {lanes.stats}", flush=True)
        group_sets, stats = {}, {}
        for role in ROLES:
            stats[role], group_sets[role] = prep_role(role, n04, n07, out, index, inventory, lanes, workers)
            if stats[role]["targets"] != previous_identity["coverage"][role]["eligible_targets"]:
                raise ValueError(f"{role} 对象分母变化")
        if group_sets["train"] & group_sets["model_val"]:
            raise ValueError("训练和验证物理分组重叠")
        assets = {p.relative_to(out).as_posix(): file_sha(p) for p in sorted(out.rglob("*"))
                  if p.is_file() and p != status_file}
        source = {p.relative_to(REPO).as_posix(): file_sha(p) for p in
                  (Path(__file__).resolve(), REPO / "src/occluactisafe/prediction/hivt_data.py")}
        identity = {"schema": 1, "n04_n07_files": FROZEN, "n04_indexes": shards, "maps": lanes.sources,
            "source_sha256": source, "assets": assets, "roles": list(ROLES), "history_steps": STEPS,
            "future_steps": STEPS, "dt_s": .1, "actor_slots": ACTORS, "lane_slots": LANES,
            "radius_m": RADIUS_M, "turn_codes": TURN_CODES, "normalization": "none_metric",
            "view_semantics": "vehicle_tracks_only_offline_annotation_history"}
        version = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        report = {"status": "completed", "source_commit": version, "identity": identity,
                  "data_sha256": digest_json(identity), "previous_coverage": previous_identity["coverage"],
                  "map_statistics": lanes.stats, "coverage": stats, "overlapping_groups": 0,
                  "elapsed_s": time.perf_counter() - start, "workers": workers}
        write_json(out / "manifest.json", report)
        for role in ROLES:
            bank = HiVTData(out, role)
            if len(bank) != stats[role]["targets"]:
                raise ValueError("最终读回分母不一致")
            bank.inputs([0, len(bank) - 1])
            bank.labels([0, len(bank) - 1])
        write_json(status_file, {"status": "completed", "manifest_sha256": file_sha(out / "manifest.json")})
        print(f"N20 输入已完成 {out} {report['data_sha256']}", flush=True)
    except BaseException:
        write_json(status_file, {"status": "failed", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get(
        "OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    n04, n07, maps, default_out = default_locations(args.dataset_root.resolve())
    prepare(n04, n07, maps, (args.output or default_out).resolve(), args.workers)
