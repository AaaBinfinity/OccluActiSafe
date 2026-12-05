"""N18 实图、地面轨迹、定位误差及无效分母；图中参考标注全部来自离线评分。"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from occluactisafe.data.adapters.spd import sha256_file
from occluactisafe.experiments.visual_fonts import configure_plot_fonts


SIDES = {"vehicle": "车端", "roadside": "路侧"}
DISTANCES = {"0_20": "0–20 m", "20_40": "20–40 m", "40_plus": "≥40 m"}
DOMAINS = ("SPD", "CARLA")
COLORS = {"vehicle": "#2864a7", "roadside": "#b34e15"}


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _source(root, name):
    hits = list(root.rglob(name))
    if len(hits) != 1:
        raise ValueError(f"需且只需一份 {name}，实际 {len(hits)} 份")
    return hits[0]


def _side(meta):
    return {"vehicle": "vehicle", "vehicle-side": "vehicle",
            "roadside": "roadside", "infrastructure-side": "roadside"}[meta["camera_side"]]


def _metric_rows(spd_path, carla_path, metadata):
    rows = []
    for frame in _rows(spd_path):
        key = frame["key"]
        meta = metadata[key]
        for ref in frame["references"]:
            rows.append(dict(domain="SPD", key=key, side=_side(meta), band=ref["distance_band"],
                             matched=ref["track_id"] is not None, error=ref["error_m"],
                             gt=ref["ground_truth_xy_m"], xy=ref.get("projected_xy_m"),
                             track=ref["gt_track_id"], episode=meta["namespace"]["episode_id"],
                             time=meta["timestamp_s"]))
    for ref in _rows(carla_path):
        meta = metadata[ref["key"]]
        rows.append(dict(domain="CARLA", key=ref["key"], side=ref["role"],
                         band={"0_20m":"0_20", "20_40m":"20_40", "40m_plus":"40_plus"}[ref["range_bin"]],
                         matched=ref["raw_index"] is not None, error=ref["proxy_error_m"],
                         gt=ref["reference_xy_proxy_m"], xy=ref["predicted_xy_m"],
                         track=ref["track_id"], episode=meta["namespace"]["episode_id"],
                         time=meta["timestamp_s"]))
    for row in rows:
        if row["error"] is not None and (not row["matched"] or not np.isfinite(row["error"]) or row["error"] < 0):
            raise ValueError("误差行与有效配对不一致")
    return rows


def _metrics_figure(rows):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for i, domain in enumerate(DOMAINS):
        for j, (band, caption) in enumerate(DISTANCES.items()):
            ax = axes[i, j]
            any_data = False
            for side, label in SIDES.items():
                selected = [r for r in rows if (r["domain"], r["band"], r["side"]) == (domain, band, side)]
                errors = sorted(r["error"] for r in selected if r["error"] is not None)
                if errors:
                    ax.step([errors[0], *errors], np.arange(len(errors)+1)/len(errors),
                            where="post", color=COLORS[side], linewidth=1.8,
                            label=f"{label} {len(errors)}/{len(selected)}")
                    any_data = True
                else:
                    ax.plot([], [], color=COLORS[side], label=f"{label} 0/{len(selected)}")
            if domain == "SPD" and band in ("0_20", "20_40"):
                ax.axvline(.5 if band == "0_20" else 1., color="#4b5563", linestyle=":",
                           label="N16 的 p95 上限")
            if not any_data:
                ax.text(.5, .43, "无可估计配对", ha="center", transform=ax.transAxes)
            ax.set(title=f'{domain}  ·  {caption}', ylim=(-.02, 1.04),
                   xlabel="底面中心误差 / m" if domain == "SPD" else "框底接地点代理差 / m",
                   ylabel="累计比例")
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(alpha=.2)
    fig.suptitle("地面定位误差的经验分布   |   图例为可估计配对数 / 参考目标数")
    return fig


def _availability_figure(rows):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    for ax, domain in zip(axes, DOMAINS):
        values = np.full((4, 3), np.nan)
        for i, side in enumerate(SIDES):
            for j, band in enumerate(DISTANCES):
                selected = [r for r in rows if (r["domain"], r["side"], r["band"]) == (domain, side, band)]
                missing = sum(not r["matched"] for r in selected)
                invalid = sum(r["matched"] and r["error"] is None for r in selected)
                for row, count in ((2*i, missing), (2*i+1, invalid)):
                    if selected:
                        values[row, j] = count/len(selected)
                    ax.text(j, row, f"{count}/{len(selected)}" if selected else "无参考目标",
                            ha="center", va="center", color="#212a37",
                            bbox=dict(facecolor="white", alpha=.78, edgecolor="none", pad=2))
        im = ax.imshow(values, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(3), DISTANCES.values())
        ax.set_yticks(range(4), ["车端未匹配", "车端匹配后无米制对", "路侧未匹配", "路侧匹配后无米制对"])
        ax.set_title(domain + ("  ·  地面定位" if domain == "SPD" else "  ·  可见框底代理"))
    fig.colorbar(im, ax=axes, label="占该相机与距离层全部参考目标的比例", shrink=.8)
    fig.suptitle("未形成可评分位置的参考目标   |   单元格为次数 / 同层参考目标数")
    return fig


def _trajectory_figure(rows):
    from matplotlib import pyplot as plt

    tracks = defaultdict(list)
    for row in rows:
        tracks[row["domain"], row["side"], row["episode"], row["track"]].append(row)
    selected = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax_row, domain in zip(axes, DOMAINS):
        for ax, (side, side_name) in zip(ax_row, SIDES.items()):
            choices = [(sum(r["error"] is not None for r in pts), key, pts)
                       for key, pts in tracks.items() if key[:2] == (domain, side)]
            choices.sort(key=lambda v: (-v[0], v[1]))
            ax.set(title=f"{domain} · {side_name}", xlabel="相对 X / m", ylabel="相对 Y / m")
            if not choices or choices[0][0] == 0:
                ax.text(.5, .5, "无有效轨迹对", ha="center", transform=ax.transAxes)
                continue
            count, key, track = choices[0]
            track = sorted(track, key=lambda r:r["time"])
            paired = [r for r in track if r["error"] is not None]
            origin = np.array(paired[0]["gt"])
            predicted = np.array([r["xy"] for r in paired]) - origin
            reference = np.array([r["gt"] for r in paired]) - origin
            # 逐帧散点与同帧连线；缺失位置不插值，不跨缺口连成轨迹。
            ax.plot(np.vstack((reference[:,0], predicted[:,0])), np.vstack((reference[:,1], predicted[:,1])),
                    color="#94a3b8", linewidth=.6, alpha=.4)
            ax.scatter(*reference.T, s=14, facecolors="none", edgecolors="#475569",
                       label="离线底面中心" if domain == "SPD" else "可见框底代理")
            ax.scatter(*predicted.T, s=9, color=COLORS[side], label="实际预测投影")
            ax.scatter(*predicted[0], s=65, marker="s", facecolors="none", edgecolors="#111827", label="首个有效帧")
            ax.scatter(*predicted[-1], s=65, marker="x", color="#111827", label="末个有效帧")
            ax.set_title(f"{domain} · {side_name}  |  {count}/{len(track)} 帧")
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
            ax.set_aspect("equal", adjustable="datalim")
            selected[f"{domain}/{side}"] = dict(episode=key[2], track_id=key[3], pairs=count,
                 references=len(track), origin_m=origin.tolist(), first_key=paired[0]["key"],
                 last_key=paired[-1]["key"], first_capture_s=paired[0]["time"], last_capture_s=paired[-1]["time"])
    fig.suptitle("各相机有效配对最多的一条轨迹   |   连线表示同帧参考点与预测点偏差")
    return fig, selected


def _overlay_figure(meta, predictions, image_path):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from PIL import Image

    with Image.open(image_path) as opened:
        rgb = np.asarray(opened.convert("RGB"))
    fig, ax = plt.subplots(figsize=(11.5, 6.8), constrained_layout=True)
    ax.imshow(rgb)
    for row in meta["gt"]:
        x, y, right, bottom = row["xyxy"]
        ax.add_patch(Rectangle((x,y), right-x, bottom-y, linewidth=1.2, facecolor="none",
                               edgecolor="#46beef", linestyle="--"))
    for row in predictions:
        x, y, right, bottom = row["xyxy"]
        color = "#35e694" if row["valid"] else "#ff9c3c"
        ax.add_patch(Rectangle((x,y), right-x, bottom-y, linewidth=1.4, facecolor="none", edgecolor=color))
        ax.scatter((x+right)/2, bottom, s=14, color=color, marker="+")
    n = sum(p["valid"] for p in predictions)
    ax.legend(handles=[Patch(color="#46beef", label="离线参考框"), Patch(color="#35e694", label="有效投影"),
                       Patch(color="#ff9c3c", label="缺少有效投影")], loc="upper right", ncols=3, fontsize=8)
    ax.set_axis_off()
    ax.set_title(f'{meta["domain"]} · {SIDES[_side(meta)]}   |   {n}/{len(predictions)} 个预测有效'
                 f'   ·   {len(meta["gt"])} 个参考框\n{meta["key"]}   ·   采集 {meta["timestamp_s"]:.6f} s',
                 fontsize=11)
    return fig


def write_study_figures(run_dir, dataset_root, development_root):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    configure_plot_fonts()
    run, dataset_root, development_root = map(Path, (run_dir, dataset_root, development_root))
    folder = run / "中文图集"
    folder.mkdir(parents=True, exist_ok=True)
    spd = _source(run, "逐帧逐目标离线定位评分.jsonl")
    carla = _source(run, "逐目标可见接地点代理.jsonl")
    spd_tracks = _source(run, "真实像素轨迹与投影审计.jsonl")
    carla_tracks = _source(run, "逐预测投影及无效原因.jsonl")
    index = development_root / "验证数据元信息/逐帧数据索引.jsonl"
    metadata = {m["key"]: m for m in _rows(index)}
    rows = _metric_rows(spd, carla, metadata)
    sources = {str(f): sha256_file(f) for f in (spd, carla, spd_tracks, carla_tracks, index)}
    outputs = []
    def save(fig, title, inputs, details):
        try:
            for ext in ("png", "svg"):
                target = folder / f"{title}.{ext}"
                fig.savefig(target, dpi=175, metadata={"Date":None} if ext == "svg" else None)
                outputs.append(dict(file=target.name, sha256=sha256_file(target), sources=list(map(str, inputs)),
                                    **details))
        finally:
            plt.close(fig)

    metric_sources = [spd, carla, index]
    with plt.rc_context({"svg.hashsalt":"OccluActiSafe-N18", "path.simplify":False}):
        denominators = {d:sum(r["domain"] == d for r in rows) for d in DOMAINS}
        save(_metrics_figure(rows), "按相机与距离的定位误差累计分布", metric_sources, dict(references=denominators))
        save(_availability_figure(rows), "按相机与距离的未匹配及无效定位", metric_sources, dict(references=denominators))
        trajectory, examples = _trajectory_figure(rows)
        save(trajectory, "双视角实际地面轨迹与同帧误差", metric_sources, dict(selected=examples))
        carla_frames = defaultdict(list)
        for p in _rows(carla_tracks):
            carla_frames[p["key"]].append(p)
        frame_lists = (("SPD", ((f["key"], f["tracks"]) for f in _rows(spd_tracks)), spd_tracks),
                       ("CARLA", carla_frames.items(), carla_tracks))
        for domain, frames, audit in frame_lists:
            selected = {}
            for key, tracks in frames:
                side = _side(metadata[key])
                for tag, condition in (("含有效投影", any(t["valid"] for t in tracks)),
                                       ("含无效投影", any(not t["valid"] for t in tracks))):
                    if condition and (side,tag) not in selected:
                        selected[side,tag] = (key, tracks)
            exported = set()
            for (side, tag), (key, tracks) in selected.items():
                if key in exported:
                    continue
                exported.add(key)
                meta = metadata[key]
                image_path = Path(meta["original_source_image"])
                if not image_path.exists():
                    original_parts = image_path.parts
                    anchor = next((i for i,p in enumerate(original_parts) if p == dataset_root.name), None)
                    if anchor is None:
                        raise FileNotFoundError(image_path)
                    image_path = dataset_root.joinpath(*original_parts[anchor+1:])
                image_sha = sha256_file(image_path)
                if image_sha != meta["image_sha256"]:
                    raise ValueError(f"实际样例 RGB SHA 不符：{key}")
                sources[str(image_path)] = image_sha
                save(_overlay_figure(meta, tracks, image_path), domain+SIDES[side]+tag+"实图",
                     [audit, index, image_path], dict(key=key, capture_s=meta["timestamp_s"],
                     resolution_px=[meta["width"], meta["height"]], references=len(meta["gt"]),
                     projected=sum(t["valid"] for t in tracks), candidates=len(tracks)))
    report = dict(figure_files=len(outputs), sources_sha256=sources, outputs=outputs)
    (folder/"图表来源与哈希.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                              allow_nan=False) + "\n", encoding="utf-8")
    return report
