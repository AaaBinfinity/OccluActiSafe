"""N20 三种子结果独立复核，生成六模式实测轨迹、漏预测案例和跨种子指标图。"""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from prepare_n20_data import default_locations, file_sha, write_json
from occluactisafe.evaluation.hivt_result_audit import CATEGORIES, SEEDS, audit_results


def resolve_runs(given, runs_root, pattern="n20_hivt_*"):
    result = {}
    for seed in SEEDS:
        name = f"seed_{seed}"
        if given:
            sources = [r / name for r in given if (r / name / "result.json").is_file()]
        else:
            sources = [p.parent for p in runs_root.glob(f"{pattern}/{name}/result.json")]
        completed = []
        for p in sources:
            status = json.loads((p / "result.json").read_bytes())
            if status.get("status") == "completed" and status.get("seed") == seed:
                completed.append(p.resolve())
        if len(set(completed)) != 1:
            raise ValueError(f"seed {seed} 找到 {len(set(completed))} 个完成结果，需用 --run 明确唯一来源")
        result[seed] = completed[0]
    return result


def render_examples(root, summary, examples, *, model_name="HiVT", comparison_displacements=None):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "svg.fonttype": "none", "path.simplify": False})
    outputs = []
    palette = ("#076597", "#e66b20", "#28835b", "#8f53a6", "#bf4144", "#97751e")
    def save(fig, title, source):
        for ext in ("png", "svg"):
            path = root / f"{title}.{ext}"
            fig.savefig(path, dpi=160)
            outputs.append({"file": path.name, "sha256": file_sha(path), "source": source})
        plt.close(fig)
    for seed, cases in examples.items():
        for case in cases:
            cat = CATEGORIES[case["key"]["category"]]
            fig, (map_ax, prob_ax) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [3, 1.3]},
                                                  layout="constrained")
            start = np.asarray(case["lane_start_m"]).reshape(-1, 2)
            seg = np.asarray(case["lane_vectors_m"]).reshape(-1, 2)
            map_ax.add_collection(LineCollection(np.stack((start, start + seg), axis=1), colors="#bdc1c7", linewidth=1,
                                                 label="静态地图局部车道"))
            history = np.where(np.asarray(case["observed"])[:, None], case["history_m"], np.nan)
            truth = np.array(case["truth_m"])
            modes = np.asarray(case["modes_m"])
            map_ax.plot(*history.T, color="#242527", linewidth=2, label="实测历史")
            for i, (mode, color) in enumerate(zip(modes, palette)):
                map_ax.plot(*mode.T, color=color, linewidth=1.6, alpha=.95)
                map_ax.scatter(*mode[-1], color=color, s=25)
            map_ax.plot(*truth.T, color="black", linewidth=2, linestyle="--", label="离线真实未来")
            map_ax.scatter(0, 0, s=25, color="#242527")
            map_ax.scatter(*truth[-1], marker="x", s=55, color="black")
            # 样例用于比较预测和真值；视窗随轨迹取值，背景车道可延展至窗外。
            pts = np.vstack((history[np.isfinite(history).all(axis=1)], truth, modes.reshape(-1,2)))
            low, high = pts.min(axis=0), pts.max(axis=0)
            mid, half = (low + high) / 2, max(np.max(high - low) * .59, 2.)
            map_ax.set(xlim=(mid[0]-half, mid[0]+half), ylim=(mid[1]-half, mid[1]+half), aspect="equal",
                       xlabel="N04 局部横坐标（米）", ylabel="N04 局部纵坐标（米）")
            map_ax.legend(loc="best", fontsize=8)
            names = [f"模式 {i+1}" + ("（最高）" if i == case["top_mode_index"] else "") for i in range(6)]
            prob = np.asarray(case["probabilities"])
            prob_ax.barh(names, prob, color=palette)
            prob_ax.invert_yaxis()
            for j, p in enumerate(prob):
                prob_ax.text(min(p+.015, .84), j, f"{p*100:.2f}%", va="center", fontsize=8)
            prob_ax.set_xlim(0, 1)
            prob_ax.set_xlabel("模型模式概率")
            metrics = case["metrics"]
            fig.suptitle(f"种子 {seed} · {cat} · {'、'.join(case['tags'])}\n"
                         f"目标 {case['key']['track_id']}，5 s，Top-1 ADE {metrics['ADE_m']:.2f} m，"
                         f"minFDE {metrics['minFDE_m']:.2f} m")
            stem = f"种子{seed}_{cat}_{'与'.join(case['tags'])}_对象{case['index']}"
            save(fig, stem, "逐例六模式实测原值.json")
    fig, (errors, miss) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios":[3,1]}, layout="constrained")
    fields = ("ADE_m","FDE_m","minADE_m","minFDE_m")
    for seed, offset, shade in zip(SEEDS, (-.25,0,.25), palette):
        data = summary["seeds"][str(seed)]["metrics"]["overall"]
        errors.bar(np.arange(4)+offset,[data[k] for k in fields],width=.24,color=shade,label=f"种子 {seed}")
        miss.bar(str(seed),100*data["MissRate"],color=shade)
    errors.set(xticks=np.arange(4),xticklabels=("ADE","FDE","minADE","minFDE"),ylabel="误差（米）")
    errors.legend()
    miss.set(xlabel="种子", ylabel="漏预测率（%）")
    fig.suptitle("同一组 11,808 个真实验证目标，六模式预测")
    save(fig, "三个种子真实验证误差与漏预测率", "三种子独立结果核验.json")
    fig, axes = plt.subplots(1,3,figsize=(12,4),sharey=True,layout="constrained")
    for axis,seed in zip(axes,SEEDS):
        record=summary["seeds"][str(seed)]["endpoint_displacements"]
        current = "hivt_top_mode_m" if model_name=="HiVT" else "rc_stgt_top_mode_m"
        for field,label,color in zip(("ground_truth_m",current,"n07_gru_top_mode_m"),
                                     ("真实标签",model_name,"N07 GRU"),palette):
            axis.plot(record["percentiles"],record[field],marker="o",color=color,label=label)
        if comparison_displacements:
            axis.plot(record["percentiles"],comparison_displacements[str(seed)],marker="s",color=palette[3],label="N20 HiVT")
        axis.set(xlabel="位移分位（%）",xticks=record["percentiles"],title=f"种子 {seed}")
    axes[0].set_ylabel("距历史末点的五秒位移（米）")
    axes[-1].legend()
    fig.suptitle("同对象最高概率模式的五秒位移分布")
    save(fig,"预测与真实五秒位移分布","三种子独立结果核验.json")
    return outputs


def run(runs, cache, n07, out):
    summary, examples = audit_results(runs, cache, n07)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "三种子独立结果核验.json", summary)
    write_json(out / "逐例六模式实测原值.json", examples)
    outputs = render_examples(out, summary, examples)
    sources = {name: file_sha(out / name) for name in ("三种子独立结果核验.json", "逐例六模式实测原值.json")}
    write_json(out / "图表来源与哈希.json", {"status":"verified","sources":sources,"outputs":outputs})
    return len(outputs)


if __name__ == "__main__":
    _, n07, _, cache = default_locations(Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", help="完整训练 run，可重复指定不同种子的目录")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or cache.parents[1] / "03_验收证据" / ("n20_hivt_independent_" + uuid4().hex)
    runs = resolve_runs(args.run, cache.parent)
    print(f"独立复核完成，{run(runs, cache, n07, out)} 张中文图：{out}")
