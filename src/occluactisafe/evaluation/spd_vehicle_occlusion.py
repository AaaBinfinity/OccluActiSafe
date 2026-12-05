"""复放 N18 真实 SPD 同帧车辆观测，单独输出格心可能遮挡及视觉样例。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
from PIL import Image

from occluactisafe.data.adapters.spd import resolve_index_path
from occluactisafe.perception import vehicle_occlusion
from occluactisafe.perception.vehicle_occlusion import possible_vehicle_occlusion, run_mask


MAIN_RUN = "n18_projection_98c4d5180e5b4ec090083766a21ea249"
MANIFEST_SHA = "259e40edcf791296b2194f190f095c51213df7cc834cf0b19aab83d93e0a7881"
SOURCE_FILES = ("真实像素轨迹与投影审计.jsonl", "逐帧双侧时钟与内外参.jsonl",
                "拟合序列双帧路面标定.json", "路侧地图单应性与内参.json")
NAMES = {"vehicle-side": "车端", "infrastructure-side": "路侧"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def paths_and_hashes(directory):
    manifest = directory / "产物清单.json"
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError("主运行清单与冻结版本不符")
    records = {r["path"]: r for r in json.loads(manifest.read_bytes())}
    files = [directory / "spd" / name for name in SOURCE_FILES]
    hashes = {p.name: sha(p) for p in files}
    for p in files:
        if hashes[p.name] != records[f"spd/{p.name}"]["sha256"]:
            raise ValueError(f"在线源文件 SHA 不符：{p}")
    return files, hashes


def frame_pose(frame, fixed):
    if frame["side"] == "vehicle-side":
        return frame.get("estimated_capture_camera_to_world")
    key = frame.get("fixed_calibration_sha256")
    if not key:
        return None
    calibration = fixed[f"{frame['site']}/{key}"]
    if calibration["K"] != frame["camera_K"]:
        raise ValueError("固定外参与当前内参不匹配")
    return calibration["camera_to_world"]


def render(output, row, rgb_path, map_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts

    configure_plot_fonts()
    masks = row["grid"]
    site, side = row["site"], NAMES[row["side"]]
    fig, (pixels, ground) = plt.subplots(1, 2, figsize=(13., 5.8), gridspec_kw={"width_ratios": [1.55, 1.]},
                                         layout="constrained")
    with Image.open(rgb_path) as image:
        pixels.imshow(image, interpolation="nearest")
    for vehicle in masks["eligible_vehicles"]:
        left, top, right, bottom = vehicle["xyxy"]
        color = "#ff901e" if vehicle["possible_cells"] else "#38d8df"
        pixels.add_patch(Rectangle((left, top), right-left, bottom-top, fill=False, edgecolor=color, linewidth=1.2))
        pixels.plot(*vehicle["contact_uv"], ".", color=color, markersize=4)
    pixels.set_axis_off()
    pixels.set_title("同帧相机原图与已见车辆框")
    colors = ["#d9dcdf", "#b1d5e7", "#ed922e"]
    inside = run_mask(masks["inside_image_row_runs"], masks["shape_rows_cols"])
    possible = run_mask(masks["possible_occluded_row_runs"], masks["shape_rows_cols"])
    bounds = masks["grid_bounds_xy_m"]
    cx, cy = row["camera_xy_m"]
    extent = (bounds[0]-cx, bounds[2]-cx, bounds[1]-cy, bounds[3]-cy)
    ground.imshow(inside.astype(int) + possible, cmap=ListedColormap(colors), origin="lower", extent=extent,
                  vmin=0, vmax=2, interpolation="nearest")
    lanes = json.loads(map_path.read_bytes())["LANE"]
    lines = []
    for lane in lanes.values():
        xy = np.array([tuple(map(float, s.strip("()").split(","))) for s in lane["centerline"]]) - [cx, cy]
        if len(xy) > 1 and (np.abs(xy) <= max(extent)).all(axis=1).any():
            lines.append(xy)
    ground.add_collection(LineCollection(lines, colors="#48565e", linewidths=.6, alpha=.7))
    for vehicle in masks["eligible_vehicles"]:
        x, y = vehicle["xy_m"]
        ground.plot(x-cx, y-cy, ".", color="#273039", markersize=3, clip_on=True)
    ground.plot(0, 0, "k^", markersize=6)
    ground.set(xlim=extent[:2], ylim=extent[2:], xlabel="地图 X 相对相机（m）", ylabel="地图 Y 相对相机（m）",
               title=f"地面格心 · 可能遮挡 {int(possible.sum())} / {possible.size} 格")
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(colors, ("视锥外", "视锥内", "车辆框后可能遮挡"))],
               loc="outside lower center", ncols=3)
    fig.suptitle(f"{site} · {side} · 序列 {row['sequence']} / 帧 {row['frame']} · 采集 {row['capture_us']/1e6:.6f} s\n"
                 "占用全部未知。静态车道中心线和已见车辆地面接点仅作定位参照。", fontsize=13)
    files = []
    for extension in ("png", "svg"):
        path = output / f"{site}_{side}_{row['sequence']}_{row['frame']}_车辆框与可能遮挡.{extension}"
        fig.savefig(path, dpi=155)
        files.append(dict(path=path.name, sha256=sha(path)))
    plt.close(fig)
    return files


def run(dataset, output_parent):
    family = dataset / "artifacts/节点资料/N18_相机标定与视频融合"
    files, hashes = paths_and_hashes(family / "02_运行产物" / MAIN_RUN)
    tracks, calibrations, planes, fixed = files
    ground = json.loads(planes.read_bytes())
    fixed = json.loads(fixed.read_bytes())
    spd = dataset / "V2X-Seq-SPD"
    index, index_hash = {}, {}
    for side in NAMES:
        p = spd / "V2X-Seq-SPD" / side / "data_info.json"
        index_hash[side] = sha(p)
        for r in json.loads(p.read_bytes()):
            index[side, r["sequence_id"], r["frame_id"]] = (int(r["image_timestamp"]), r["image_path"])
    out = output_parent / f"n18_spd_occlusion_{uuid4().hex}"
    out.mkdir(parents=True, exist_ok=False)
    figure_dir = out / "中文图集"
    figure_dir.mkdir()
    counts = defaultdict(Counter)
    examples, seen = {}, set()
    raw = out / "逐帧已见车辆与可能遮挡格心.jsonl"
    with tracks.open(encoding="utf-8") as tf, calibrations.open(encoding="utf-8") as cf, raw.open("x", encoding="utf-8") as wf:
        for track_line, camera_line in zip(tf, cf, strict=True):
            observed, frame = json.loads(track_line), json.loads(camera_line)
            side, seq, fid = frame["side"], frame["sequence"], frame["frame"]
            key = f"spd_{side}_{seq}_{fid}"
            if key in seen or not key == observed["key"] == frame["key"]:
                raise ValueError("同帧轨迹与相机键不匹配或重复")
            seen.add(key)
            us, relative = index[side, seq, fid]
            if us != frame["capture_us"]:
                raise ValueError("官方 RGB 采集时刻与回放不一致")
            path, _ = resolve_index_path(spd, side, relative, kind="image")
            if path is None:
                raise FileNotFoundError(relative)
            with Image.open(path) as image:
                size = image.size
            site = frame["site"]
            pose = frame_pose(frame, fixed)
            grid = possible_vehicle_occlusion(frame, observed["tracks"], pose, ground[site]["ground_plane"], size)
            row = {k: frame[k] for k in ("key", "site", "side", "sequence", "frame", "capture_us", "replay_source_available_s")}
            row.update(image_relative_path=relative, image_size=list(size), grid=grid,
                       camera_xy_m=None if pose is None else np.asarray(pose)[:2, 3].tolist())
            wf.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            stats = counts[side]
            stats["frames"] += 1
            stats["invalid_geometry"] += grid["status"] != "ok"
            stats["frames_with_possible_occlusion"] += bool(grid["possible_occluded_cells"])
            for field in ("evaluated_occluders", "possible_occluded_cells", "unknown_occupancy_cells", "certified_free_cells"):
                stats[field] += grid[field] or 0
            # 展示首个有候选的同站同侧时刻，及每类相机首个无候选的有效样例。
            selection = (site, side) if grid["possible_occluded_cells"] else ("无候选", side)
            if grid["status"] == "ok" and selection not in examples:
                examples[selection] = row, path

    if len(seen) != 4275:
        raise ValueError(f"冻结开发分母应为 4275，实际 {len(seen)}")
    raw_hash = sha(raw)
    assets = []
    for label, (row, path) in examples.items():
        map_path = spd / "V2X-Seq-SPD/maps" / (row["site"] + ".json")
        assets.append(dict(selection=list(label), key=row["key"], rgb=str(path), rgb_sha256=sha(path),
                           map=str(map_path), map_sha256=sha(map_path), files=render(figure_dir, row, path, map_path)))
    dump(figure_dir / "车辆可能遮挡图表来源与哈希.json", dict(raw=raw.name, raw_sha256=raw_hash, samples=assets))
    result = dict(run_id=out.name, code_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True).strip(),
        source_run=MAIN_RUN, source_manifest_sha256=MANIFEST_SHA, online_files_sha256=hashes,
        source_sha256={p.name: sha(p) for p in (Path(__file__), Path(vehicle_occlusion.__file__))},
        source_image_index_sha256=index_hash, counts=counts, raw=raw.name, raw_sha256=raw_hash,
        figures_manifest_sha256=sha(figure_dir / "车辆可能遮挡图表来源与哈希.json"),
        frames=len(seen), figures=2*len(assets), resolution_m=2., half_extent_m=60.,
        method="格心经冻结针孔模型投进已见同帧车辆框内，且其地图水平距离大于该车有效底部接点的水平距离。",
        limitations=["矩形框可能含背景或遮挡物。未观测到车辆、接地无效或格心未命中均不能证明无遮挡。",
                     "粗网格、路面近似、框底定位和图像畸变模型均影响估计。未提供独立遮挡真值，误判率不可计算。",
                     "每帧按单源回放可用时刻产生；真实道路跨端传输和接收时延缺失。全部格子的占用未知。"])
    dump(out / "真实车辆框遮挡与未知区复核.json", result)
    return out, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    parser.add_argument("--output-parent", type=Path)
    args = parser.parse_args(argv)
    parent = args.output_parent or args.dataset_root / "artifacts/节点资料/N18_相机标定与视频融合/04_开发与复核"
    out, result = run(args.dataset_root, parent)
    print(out, result["frames"], result["figures"])


if __name__ == "__main__":
    main()
