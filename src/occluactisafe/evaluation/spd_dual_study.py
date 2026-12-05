"""N18 同截止双臂源端研究。默认从冻结投影重建 N02，核验旧联合回放后独立评分。"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np

from occluactisafe.evaluation.projection_metrics import file_sha, records
from occluactisafe.evaluation.spd_source_replay import (
    ARM_KEYS, FREEZE, MAIN_RUN, ONLINE, audit_joint, dump, verified_file, write_online,
)


def track_series(online):
    """只在首个开发通行中选取真实测量时刻最多的车端轨迹；平手按来源键顺序。"""
    support = defaultdict(set)
    episode = None
    for row in records(online):
        if episode is None:
            episode = row["episode"]
        if row["episode"] != episode:
            break
        for agent in row["arms"]["vehicle"]["agents"]:
            for src in agent["sources"]:
                support[tuple(src["key"])].add(src["observation_time"])
    selected = min(support, key=lambda key: (-len(support[key]), key))
    series = {arm: [] for arm in ARM_KEYS}
    for row in records(online):
        if row["episode"] != episode:
            break
        for arm in ARM_KEYS:
            for agent in row["arms"][arm]["agents"]:
                chosen = next((s for s in agent["sources"] if tuple(s["key"]) == selected), None)
                if chosen is None:
                    continue
                series[arm].append(dict(cutoff_s=row["cutoff_s"], fused_xy_m=agent["xy_m"], last_seen=agent["last_seen_time"],
                    age_s=agent["age_s"], trace_xy_m2=sum(agent["covariance_xy_m2"][i][i] for i in (0,1)),
                    unified_id=agent["unified_id"], source_observation_s=chosen["observation_time"],
                    source_measurement_xy_m=chosen["measurement_xy_m"]))
    return dict(episode=episode, selected_source_key=selected, distinct_source_updates=len(support[selected]), series=series)


def figures(output, result):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts

    configure_plot_fonts()
    root = output / "中文图集"
    root.mkdir()
    assets = []
    def save(fig, name):
        for ext in ("png","svg"):
            path = root / f"{name}.{ext}"
            fig.savefig(path, dpi=160)
            assets.append(dict(path=path.name, sha256=file_sha(path)))
        plt.close(fig)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8,4.8), layout="constrained")
    labels = ["仅车端", "双侧融合"]
    colors = ["#28728c", "#ae542f"]
    values = [result["arms"][arm]["correct_frames"] for arm in ARM_KEYS]
    denom = result["reference_frames"]
    cols = left.bar(labels, values, color=colors)
    left.bar_label(cols, labels=[f"{value:,}/{denom:,}\n{value/denom:.1%}" for value in values], padding=3)
    left.set(title="可唯一归属的目标帧", ylabel="物理目标×官方配对帧", ylim=(0, denom*1.10))
    groups = ("both_correct", "vehicle_only", "joint_only", "neither_correct")
    labels = ("两臂均可", "仅车端可", "仅双侧可", "两臂均不可")
    coll = right.barh(labels, [result["paired"][k] for k in groups], color="#697a87")
    right.bar_label(coll, fmt="%d", padding=3)
    right.set(title="同一物理目标帧的配对计数", xlabel="物理目标×官方配对帧")
    right.margins(x=.20)
    fig.suptitle(f"SPD 开发序列 · 相同源端截止 · {denom:,} 个参考目标帧\n归属依据离线核验；截止时间使用源处理完成时间。",
                 fontsize=13)
    save(fig, "双臂共同截止物理目标覆盖")

    trace = track_series(output/ONLINE)
    tracefile = output / "示例轨迹双臂位置年龄与协方差原值.json"
    dump(tracefile, trace)
    fig, (map_ax, age_ax) = plt.subplots(1,2, figsize=(12.5,5.2), layout="constrained")
    baseline = trace["series"]["vehicle"]
    origin = np.asarray(baseline[0]["source_measurement_xy_m"])
    unique = {r["source_observation_s"]:r["source_measurement_xy_m"] for r in baseline}
    raw = np.asarray(list(unique.values())) - origin
    map_ax.scatter(raw[:,0],raw[:,1],s=7,c="#333333",label="车端原始接地点", zorder=4)
    offset = min(row["cutoff_s"] for rows in trace["series"].values() for row in rows)
    for arm, name, color in zip(ARM_KEYS, ("仅车端", "同截止双侧"), colors):
        rows = trace["series"][arm]
        xy = np.asarray([r["fused_xy_m"] for r in rows]) - origin
        map_ax.plot(xy[:,0], xy[:,1], label=name, color=color, lw=1.4)
        age_ax.plot([r["cutoff_s"]-offset for r in rows], [r["age_s"] for r in rows],
                    label=name, color=color, lw=1.1)
    map_ax.set(title="同一来源轨迹的 N09 位置", xlabel="地图 X 相对首个接地点（m）", ylabel="地图 Y 相对首个接地点（m）",
               aspect="equal")
    age_ax.set(title="代表源距上次可见的时间", xlabel="相对首个显示截止（s）", ylabel="观测年龄（s）")
    for ax in (map_ax, age_ax):
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle(f"SPD {trace['episode']} · {trace['selected_source_key'][-1]}\n"
                 f"选取依据为首段内真实测量时刻数（{len(unique)}）；两臂统一身份各自独立。", fontsize=12)
    save(fig, "同一车端轨迹双臂位置与观测年龄")
    sources = {name:file_sha(output/name) for name in (ONLINE, "双臂物理目标覆盖汇总.json", tracefile.name)}
    dump(root/"双臂回放图表来源与哈希.json", dict(sources=sources, assets=assets))
    return len(assets)


def finish(main, out):
    from occluactisafe.evaluation import spd_dual_coverage

    freeze = json.loads((out/FREEZE).read_bytes())
    online = out / ONLINE
    if freeze["source_run"] != MAIN_RUN or file_sha(online) != freeze["online_sha256"]:
        raise ValueError("离线评分前在线输出封存校验失败")
    agreement = audit_joint(main, online)
    reference, ref_sha = verified_file(main, "共同目标逐源发现明细.jsonl")
    score = spd_dual_coverage.score_coverage(online, reference, out)
    num_images = figures(out, score)
    if file_sha(online) != freeze["online_sha256"]:
        raise ValueError("评分阶段改变了冻结的在线输出")
    root = Path(__file__).resolve().parents[3]
    report = dict(run_id=out.name, replay=freeze, joint_agreement=agreement, reference_sha256=ref_sha,
                  scoring_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
                  scoring_source_sha256={p.name:file_sha(p) for p in (Path(__file__),Path(spd_dual_coverage.__file__))},
                  scoring_result_sha256=file_sha(out / "双臂物理目标覆盖汇总.json"), figures=num_images,
                  measured_field_arrival_s=None, measured_field_lead_s=None)
    dump(out/"双臂源端回放复核结果.json", report)
    names = sorted(p for p in out.rglob("*") if p.is_file())
    dump(out/"双臂回放产物清单.json", dict(files=[dict(path=p.relative_to(out).as_posix(), bytes=p.stat().st_size,
                                                     sha256=file_sha(p)) for p in names]))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--frozen-replay", type=Path, help="从本节点已写完并封存的在线结果开始离线评分")
    opts = parser.parse_args(argv)
    directory = opts.dataset_root / "artifacts/节点资料/N18_相机标定与视频融合"
    frozen = directory / "02_运行产物" / MAIN_RUN
    out = opts.frozen_replay
    if out is None:
        out = directory / "04_开发与复核" / f"n18_spd_dual_replay_{uuid4().hex}"
        out.mkdir(parents=True, exist_ok=False)
        write_online(frozen, out)
    result = finish(frozen, out)
    print(out, result["joint_agreement"], result["figures"])


if __name__ == "__main__":
    main()
