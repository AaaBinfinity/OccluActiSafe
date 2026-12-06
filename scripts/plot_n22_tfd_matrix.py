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
from occluactisafe.evaluation.hivt_result_audit import read, require
from occluactisafe.evaluation.prediction_matrix_scores import verified
from occluactisafe.experiments.prediction_matrix import publish, read_config
from occluactisafe.prediction.evaluate import sha256


NAMES = {"cv": "恒速 CV", "gru": "GRU", "hivt": "官方 HiVT", "full": "完整 RC-STGT",
         "vehicle_only": "仅车端", "equal_gate": "等权来源", "no_age": "去年龄",
         "no_relation_bias": "去边偏置", "no_spatial": "去空间交互", "no_map": "去地图"}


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
    publish(out / "图表来源与哈希.json", {"sources": {str(result_file): sha256(result_file)}, "outputs": assets,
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
