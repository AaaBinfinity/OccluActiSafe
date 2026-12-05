"""核验 N20 图缓存并用真实原值生成中文图集，不训练或读取测试标签。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from prepare_n20_data import (HiVTData, ROLES, STEPS, default_locations, file_sha, write_json)


def audit(cache, out):
    manifest = json.loads((cache / "manifest.json").read_bytes())
    for name, expected in manifest["identity"]["assets"].items():
        path = (cache / name).resolve()
        if not path.is_relative_to(cache.resolve()) or file_sha(path) != expected:
            raise ValueError(f"封存文件不一致：{name}")
    out.mkdir(parents=True, exist_ok=False)
    report, examples = {}, []
    for role in ROLES:
        bank = HiVTData(cache, role)
        expected = manifest["coverage"][role]
        if len(bank) != expected["targets"]:
            raise ValueError(f"冻结分母不符：{role}")
        neighbor_bins, lane_bins, observed_sum = Counter(), Counter(), 0
        with (cache / role / "逐对象上下文索引.jsonl").open(encoding="utf-8") as log:
            for start in range(0, len(bank), 256):
                indices = slice(start, min(start + 256, len(bank)))
                x, (y, future) = bank.inputs(indices), bank.labels(indices)
                active = x["observed"]
                lanes = x["lane_mask"]
                if (not active[:, 0].all() or not future.all() or not np.isfinite(y).all() or
                        not np.isfinite(x["positions"]).all() or np.any(x["positions"][~active]) or
                        np.any(x["positions"][:, 0, -1]) or np.any(np.linalg.norm(x["lane_vectors"][lanes], axis=-1) == 0)):
                    raise ValueError(f"真实历史、有效掩码、米制原点或车道矢量不符：{role}/{start}")
                observed_sum += int(active.sum())
                for i in range(len(y)):
                    row = json.loads(next(log))
                    key = bank.keys[start + i]
                    if row["index"] != start + i or any(row[k] != key[k] for k in ("source_file", "group_id", "track_id")):
                        raise ValueError("原序或物理分组不一致")
                    n = active[i, :, -1].sum() - 1
                    l = lanes[i].sum()
                    if not (n + 1 == len(row["actor_ids"]) and l == len(row["lane_segment_indices"]) and
                            row["actor_ids"][0] == row["track_id"] and len(set(row["actor_ids"])) == n + 1):
                        raise ValueError("逐对象来源与掩码不一致")
                    neighbor_bins[int(n)] += 1
                    lane_bins[int(l)] += 1
                    if start + i == 0:
                        examples.append({"role": role, "key": key, "anchor_time_s": row["anchor_time_s"],
                            "actor_ids": row["actor_ids"], "local_history_xy_m": x["positions"][i].tolist(),
                            "observed": active[i].tolist(), "lane_start_xy_m": x["lane_positions"][i, lanes[i]].tolist(),
                            "lane_delta_xy_m": x["lane_vectors"][i, lanes[i]].tolist(),
                            "supervision_xy_m": (y[i] - x["target_origin"][i]).tolist()})
            if next(log, None) is not None:
                raise ValueError("上下文索引多出对象")
        if {str(k): v for k,v in neighbor_bins.items()} != expected["retained_neighbor_count"] or (
                {str(k): v for k,v in lane_bins.items()} != expected["retained_lane_count"]
                or observed_sum != expected["observed_actor_history_slots"]):
            raise ValueError("逐对象独立计数与封存汇总不一致")
        report[role] = {"targets": len(bank), "neighbors": dict(neighbor_bins), "lanes": dict(lane_bins),
                        "observed_slots": observed_sum, "labeled_future_xy_points": STEPS * len(bank)}
    raw = out / "数据图集原始值.json"
    write_json(raw, {"input_data_sha256": manifest["data_sha256"], "manifest_sha256": file_sha(cache / "manifest.json"),
                     "verified_assets": len(manifest["identity"]["assets"]), "coverage": report, "examples": examples})
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "none"})
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, row, label in zip(axes, examples, ("训练集", "验证集")):
        start = np.array(row["lane_start_xy_m"]).reshape(-1, 2)
        vec = np.array(row["lane_delta_xy_m"]).reshape(-1, 2)
        ax.add_collection(LineCollection(np.stack((start, start + vec), axis=1),
                                        colors="#8b9197", linewidths=2, label="发布地图中心线"))
        for i, (track, mask) in enumerate(zip(row["local_history_xy_m"], row["observed"])):
            xy = np.where(np.asarray(mask)[:, None], track, np.nan)
            ax.plot(*xy.T, color="#005a8e" if i == 0 else "#328578", lw=2 if i == 0 else 1,
                    label="目标历史" if i == 0 else "邻车历史" if i == 1 else None)
        ax.plot(*np.array(row["supervision_xy_m"]).T, "--", color="#b65422", label="离线未来标签")
        ax.scatter(0, 0, c="#005a8e", s=26)
        ax.autoscale()
        # 两个方向按同一米制比例展示，狭长直道也保留可读的等宽画框。
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        half = max(xlim[1] - xlim[0], ylim[1] - ylim[0], 4.) * .5
        xm, ym = np.mean(xlim), np.mean(ylim)
        ax.set_xlim(xm - half, xm + half)
        ax.set_ylim(ym - half, ym + half)
        ax.set(aspect="equal", title=f"{label}首个冻结目标 {row['key']['track_id']}",
               xlabel="目标局部横坐标（米）", ylabel="目标局部纵坐标（米）")
        ax.legend(loc="upper right", fontsize=8)
    outputs = []
    def save(name):
        for ext in ("png", "svg"):
            dest = out / f"{name}.{ext}"
            figure.savefig(dest, dpi=150)
            outputs.append({"file": dest.name, "sha256": file_sha(dest), "source": raw.name})
        plt.close(figure)
    save("真实目标邻车与矢量车道")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, name, maximum, label in zip(axes, ("neighbors", "lanes"), (8, 32),
                                        ("保留邻车数（辆或人）", "保留有向车道段数（段）")):
        for role, name_cn, shift in zip(ROLES, ("训练集", "验证集"), (-.2, .2)):
            bins = report[role][name]
            ax.bar(np.arange(maximum + 1) + shift, [bins.get(i, 0) for i in range(maximum + 1)],
                   width=.4, label=name_cn)
        ax.set(xlabel=label, ylabel="目标窗口数")
        ax.legend()
    save("训练验证图上下文计数分布")
    receipt = {"status": "verified", "input_data_sha256": manifest["data_sha256"],
               "manifest_sha256": file_sha(cache / "manifest.json"), "source": raw.name,
               "raw_sha256": file_sha(raw), "outputs": outputs, "coverage": report}
    write_json(out / "图表来源与哈希.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    _, _, _, default_cache = default_locations(Path(os.environ.get(
        "OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache)
    parser.add_argument("--output", type=Path, default=default_cache.parents[1] / "03_验收证据/n20_tfd_data_20261206_v2")
    args = parser.parse_args()
    audit(args.cache, args.output)
