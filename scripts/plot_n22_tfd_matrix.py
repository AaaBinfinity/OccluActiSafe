"""从完成的同目标验证结果绘制中文对比图。直接运行选择唯一已完成矩阵。"""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occluactisafe.evaluation.hivt_result_audit import read, require, table
from occluactisafe.evaluation.prediction_matrix_scores import cv_archive, reference, verified
from occluactisafe.experiments.prediction_matrix import publish, read_config
from occluactisafe.prediction.evaluate import sha256
from occluactisafe.prediction.rc_data import RCData


NAMES = {"cv": "恒速 CV", "gru": "GRU", "hivt": "官方 HiVT", "full": "完整 RC-STGT",
         "vehicle_only": "仅车端", "equal_gate": "等权来源", "no_age": "去年龄",
         "no_relation_bias": "去边偏置", "no_spatial": "去空间交互", "no_map": "去地图"}


def selected_paths(matrix, runs):
    root = matrix.parents[4]
    def source(row):
        # 源位置在封存时使用绝对路径。盘符可能不同，随移动硬盘重新绑定 artifacts 子路径。
        text = str(row["directory"]).replace("\\", "/")
        tail = text.split("/artifacts/", 1)[1]
        folder = (root / "artifacts" / tail).resolve()
        require(folder.is_relative_to((root / "artifacts").resolve()), "预测文件地址越界")
        return folder
    selected = {r["arm"]: r for r in runs if r["arm"] in ("cv", "gru", "hivt", "full") and r["seed"] in (None, 17)}
    n07 = source(selected["gru"]).parent
    keys, truth = reference(n07)
    ids = [next(i for i,k in enumerate(keys) if k["category"] == category) for category in (0, 1, 2)]
    cfg = read(matrix / "manifest.json")["contract"]["data"]
    cache = root / "artifacts" / cfg["cache"].replace("\\", "/").split("/artifacts/", 1)[1]
    data = RCData(cache, "model_val")
    verified(cache / "manifest.json", cfg["manifest_sha256"])
    hist = data.base.inputs(ids)
    scenes = [{"index": i, "key": keys[i], "origin_n04_m": hist["target_origin"][j].tolist(),
               "observed": hist["observed"][j, 0].tolist(), "history_m": hist["positions"][j, 0].tolist(),
               "truth_m": (truth[i] - hist["target_origin"][j]).tolist(), "predictions": {}} for j, i in enumerate(ids)]
    files = {str(p): sha256(p) for p in (n07 / "model_val_cache.npz", n07 / "model_val_targets.json", cache / "manifest.json")}
    for arm, row in selected.items():
        folder = source(row)
        name = "predictions.csv" if arm == "cv" else "validation_predictions.npz"
        p = verified(folder / name, row["source_sha256"][name])
        files[str(p)] = row["source_sha256"][name]
        if arm == "cv":
            native = verified(folder / "per_agent_metrics.csv", row["source_sha256"]["per_agent_metrics.csv"])
            excluded = {(k["source_file"], k["track_id"]) for k in table(native) if k["eligible"] == "False"}
            pred, logits = cv_archive(p, keys, excluded)
        else:
            with np.load(p, allow_pickle=False) as raw:
                pred, logits = raw["predictions"], raw["logits"]
        for j, i in enumerate(ids):
            mode = int(np.argmax(logits[i]))
            scenes[j]["predictions"][arm] = {"mode": mode, "xy_m": (pred[i, mode] - hist["target_origin"][j]).tolist()}
    return scenes, files


def draw(matrix, out):
    result_file = matrix / "TFD验证矩阵.json"
    sources = read(matrix / "evidence_index.json")
    verified(result_file, sources[result_file.name])
    result = read(result_file)
    require(result["status"] == "completed" and len(result["runs"]) == 28, "28个实测结果尚未齐备")
    summary = result["summary"]
    require(set(summary) == set(NAMES), "模型/消融集合有变化")
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "path"})
    assets = []

    def finish(fig, title):
        for ext in ("png", "svg"):
            path = out / f"{title}.{ext}"
            fig.savefig(path, dpi=155)
            assets.append({"file": path.name, "sha256": sha256(path)})
        plt.close(fig)

    def points(ax, arms, metric, scope="overall"):
        y = np.arange(len(arms))
        parts = [summary[a][scope][metric] for a in arms]
        for i, part in enumerate(parts):
            scale = 100 if metric == "MissRate" else 1
            value = scale * part["mean"]
            if part["sample_sd"] is not None:
                ax.errorbar(value, i, xerr=scale * part["sample_sd"], color="#204664", capsize=3, linewidth=1.5)
            ax.scatter(value, i, s=42, color="#13516d", marker="D", zorder=3)
            raw = np.array(part["raw"]) * scale
            if len(raw) == 3:
                ax.scatter(raw, i + np.array([-.15, 0., .15]), s=15, color="#bd682f", zorder=4)
        ax.set_yticks(y, [NAMES[a] for a in arms])
        ax.invert_yaxis()
        ax.set_xlabel(f"{metric[:-2]}（米）" if metric.endswith("_m") else "终点漏预测率（%）")
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 6.4), layout="constrained")
    for ax, key in zip(axes, ("ADE_m", "minADE_m", "MissRate")):
        points(ax, list(NAMES), key)
    fig.suptitle("TFD 模型验证 · 同一 11,808 个目标的预测表现")
    fig.supxlabel("橙点为 seed 17、29、43 原值，菱形与横线为均值和样本标准差。CV 为单次确定性结果。")
    finish(fig, "十项预测方法在相同验证目标上的指标")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    labels = ["vehicle_only", "equal_gate", "no_age", "no_relation_bias", "no_spatial", "no_map"]
    for ax, metric in zip(axes, ("minADE_m", "minFDE_m")):
        reference = np.array(summary["full"]["overall"][metric]["raw"])
        for idx, seed in enumerate((17, 29, 43)):
            changes = [summary[a]["overall"][metric]["raw"][idx] - reference[idx] for a in labels]
            ax.scatter(changes, np.arange(len(labels)) + (idx-1) * .16, label=f"seed {seed}")
        ax.axvline(0, linewidth=1, color="black")
        ax.set_yticks(np.arange(len(labels)), [NAMES[a] for a in labels])
        ax.invert_yaxis()
        ax.set_xlabel(f"{metric[:-2]} 差值（米，消融值减完整模型值）")
        ax.grid(axis="x", alpha=.2)
    axes[-1].legend()
    fig.suptitle("六项单因素消融与同种子完整 RC-STGT 的误差差值")
    finish(fig, "六项消融与同种子完整模型的误差差值")
    sectors = (("0", "车辆"), ("1", "行人"), ("2", "自行车类"),
               ("vehicle_history_only", "目标仅有车端观测"), ("both_source_history", "目标含双源观测"))
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), layout="constrained")
    for ax, (key, label) in zip(axes.flat, sectors):
        points(ax, ["cv", "gru", "hivt", "full"], "minADE_m", key)
        ax.set_title(f"{label} · {summary['cv'][key]['validation_targets_per_seed']:,} 个目标")
    axes.flat[-1].remove()
    fig.suptitle("四类基线的类别与来源分层 · 预测时域 5 秒")
    finish(fig, "四类基线的类别与来源分层")
    cases, external = selected_paths(matrix, result["runs"])
    case_file = out / "三个类别原序首目标的轨迹原值.json"
    publish(case_file, {"role": "model_val", "selection": "每类按冻结原序首目标；学习模型seed17最高概率模式",
                        "dt_s": .1, "cases": cases, "source_sha256": external})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), layout="constrained")
    colors = {"cv": "#ae6743", "gru": "#20769b", "hivt": "#8b61a6", "full": "#267757"}
    for ax, case, label in zip(axes, cases, ("车辆", "行人", "自行车类")):
        history = np.array(case["history_m"])[case["observed"]]
        actual = np.vstack(([0.,0.], case["truth_m"]))
        ax.plot(*history.T, color=".55", linewidth=2, label="观测历史")
        ax.plot(*actual.T, color="black", linewidth=2, label="实测未来")
        for arm, details in case["predictions"].items():
            path = np.vstack(([0.,0.], details["xy_m"]))
            ax.plot(*path.T, label=NAMES[arm], color=colors[arm], linestyle="--", linewidth=1.2)
        ax.scatter(0, 0, color="black", s=22)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(xlabel="相对锚点 x（米）", ylabel="相对锚点 y（米）", title=f"{label} · 目标 {case['key']['track_id']}")
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle("各类别原序首个验证目标 · 四类基线实测预测与真实未来")
    fig.supxlabel("每条虚线为最高概率的一条 5 秒轨迹。学习模型使用同一种子 17。")
    finish(fig, "三类目标的真实未来与四种基线预测轨迹")
    publish(out / "图表来源与哈希.json", {"sources": {str(result_file): sha256(result_file), case_file.name: sha256(case_file)}, "outputs": assets,
            "matrix_run": matrix.name, "dispersion": "seed17/29/43 样本标准差，CV 单次", "role": "model_val"})
    return len(assets)


if __name__ == "__main__":
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-run", type=Path)
    args = parser.parse_args()
    cfg = read_config()
    runs = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", cfg["dataset_root"])) / cfg["output"]
    if args.matrix_run:
        matrix = args.matrix_run.resolve()
    else:
        ready = [p for p in runs.glob("n22_tfd_matrix_*") if (p / "TFD验证矩阵.json").is_file()]
        require(len(ready) == 1, "需要通过 --matrix-run 选择唯一已完成矩阵")
        matrix = ready[0]
    output = runs.parent / "03_验收证据" / ("n22_tfd_figures_" + uuid4().hex)
    print(f"{draw(matrix, output)} 个图文件已写入 {output}")
