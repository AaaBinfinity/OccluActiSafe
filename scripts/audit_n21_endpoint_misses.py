"""复算 TFD 验证集的多时域终点漏预测；默认读取 GRU 和速度残差的三个种子。"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts.audit_n21_decoder_comparison import CACHE_SHA, DATA_FIELDS, MATRIX, MATRIX_SHA, relocated
from occluactisafe.evaluation.hivt_result_audit import SEEDS, compare_scalars, read, require, table
from occluactisafe.evaluation.prediction_matrix_scores import reference, score_arrays, verified
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.evaluate import sha256


NODE = Path("artifacts/节点资料/N21_可靠性时空图预测")
COMPARISON = NODE / "03_验收证据/n21_decoder_comparison_9662c4658ead4076bd07909cc5acd4ef/三种子解码器与冻结基线比较.json"
COMPARISON_SHA = "f6915260f109b9ec48ba075e8c14697eb558d9bad69b3ab99a3191b28ba7cd6f"
HORIZONS = (1, 2, 3, 5)
QUANTILES = (25, 50, 75, 90, 95)
FILES = ("validation_predictions.npz", "per_agent_metrics.csv", "best.pt", "result.json")
LABELS = {"gru":"GRU", "constant_lr":"固定学习率", "incremental":"增量解码",
          "velocity_residual":"速度残差", "endpoint_supervision":"速度残差加终点监督"}
REPORT = "分时域与五秒终点漏预测诊断.json"
ROWS = "逐目标各时域终点与方向原值.csv"
CASES = "五秒长尾轨迹与六模式原值.json"


def directions(origin, truth, velocity, known):
    """锚点速度沿/横向坐标；未来弦角仅供离线分层。"""
    speed = np.linalg.norm(velocity, axis=-1)
    moving = known & (speed >= 1.)
    unit = np.zeros_like(velocity, dtype=float)
    unit[moving] = velocity[moving] / speed[moving, None]
    chord = truth[:, -1] - origin
    length = np.linalg.norm(chord, axis=-1)
    eligible = moving & (length >= 5.)
    angle = np.full(len(origin), np.nan)
    # atan2(|叉积|,点积) 在 0 和 180 度附近也能稳定区分。
    cross = unit[:, 0] * chord[:, 1] - unit[:, 1] * chord[:, 0]
    angle[eligible] = np.degrees(np.arctan2(abs(cross[eligible]), (chord * unit).sum(1)[eligible]))
    return dict(known=known, speed=speed, moving=moving, unit=unit, length=length, angle=angle)


def diagnose(pred, logits, truth, motion):
    n = len(truth)
    require(pred.shape == (n, 6, 50, 2) and logits.shape == (n, 6) and truth.shape == (n, 50, 2),
            "需要六模式、完整五秒和相同目标顺序")
    require(all(np.isfinite(a).all() for a in (truth, pred, logits)), "轨迹或概率值非有限")
    error = pred - truth[:, None]
    distance = np.linalg.norm(error, axis=-1)
    order = np.argsort(-logits, axis=1, kind="stable")
    index = np.arange(n)
    ade = distance.mean(2)
    fde = distance[:, :, -1]
    ade_mode = order[index, ade[index[:, None], order].argmin(1)]
    end_mode = order[index, fde[index[:, None], order].argmin(1)]
    data = {"top_mode": order[:, 0], "best_ADE_mode": ade_mode, "best_FDE_mode": end_mode,
            "minADE_m": ade.min(1), "ADE_winner_FDE_m": fde[index, ade_mode]}
    horizons = {}
    for seconds in HORIZONS:
        at = distance[:, :, 10 * seconds - 1]
        measures = {}
        for name, values in (("top1", at[index, order[:, 0]]), ("oracle6", at.min(1))):
            data[f"{name}_{seconds}s_m"] = values
            count = int((values > 2.).sum())
            measures[name] = {"targets": n, "miss": count, "miss_rate": count / n, "mean_FDE_m": float(values.mean())}
        horizons[str(seconds)] = measures
    best = data["oracle6_5s_m"]
    delta = error[index, end_mode, -1]
    moving, unit, angle = motion["moving"], motion["unit"], motion["angle"]
    data.update(anchor_speed_mps=np.where(motion["known"], motion["speed"], np.nan),
                displacement_m=motion["length"], chord_angle_deg=angle,
                longitudinal_m=np.where(moving, (delta * unit).sum(1), np.nan),
                lateral_m=np.where(moving, unit[:, 0] * delta[:, 1] - unit[:, 1] * delta[:, 0], np.nan))
    left, right = np.triu_indices(6, 1)
    pair = np.linalg.norm(pred[:, left, -1] - pred[:, right, -1], axis=-1)
    data.update(pair_median_m=np.median(pair, axis=1), endpoint_diameter_m=pair.max(1))
    groups = {}
    for name, selected in (("speed_at_least_1", moving), ("direction_unavailable", ~moving),
                           ("chord_below_30deg", angle < 30.), ("chord_at_least_30deg", angle >= 30.),
                           ("chord_unavailable", ~np.isfinite(angle))):
        values = best[selected]
        groups[name] = {"targets": len(values), "miss": int((values > 2.).sum()),
                        "mean_oracle6_FDE_m": float(values.mean()) if len(values) else None}
    bins = np.bincount(np.searchsorted([2., 3., 5.], best, side="left"), minlength=4).tolist()
    miss_moving = moving & (best > 2.)
    abs_long, abs_lat = abs(data["longitudinal_m"]), abs(data["lateral_m"])
    summary = dict(targets=n, horizons=horizons, five_s_bins=bins, five_s_p_m=np.percentile(best, QUANTILES).tolist(),
        groups=groups, modes_disagree=int((ade_mode != end_mode).sum()),
        ADE_winner_misses_while_endpoint_hits=int(((data["ADE_winner_FDE_m"] > 2.) & (best <= 2.)).sum()),
        ADE_winner_extra_FDE_mean_m=float((data["ADE_winner_FDE_m"] - best).mean()),
        median_of_pair_median_m=float(np.median(data["pair_median_m"])),
        median_diameter_m=float(np.median(data["endpoint_diameter_m"])), diameter_at_most_2m=int((pair.max(1) <= 2.).sum()),
        directional_targets=int(moving.sum()), directional_misses=int(miss_moving.sum()),
        abs_long_mean_m=float(abs_long[moving].mean()) if moving.any() else None,
        abs_lat_mean_m=float(abs_lat[moving].mean()) if moving.any() else None,
        miss_long_dominant=int((miss_moving & (abs_long > abs_lat)).sum()),
        miss_only_long_above_2m=int((miss_moving & (abs_long > 2.) & (abs_lat <= 2.)).sum()),
        miss_only_lat_above_2m=int((miss_moving & (abs_lat > 2.) & (abs_long <= 2.)).sum()),
        miss_both_above_2m=int((miss_moving & (abs_long > 2.) & (abs_lat > 2.)).sum()),
        miss_neither_component_above_2m=int((miss_moving & (abs_long <= 2.) & (abs_lat <= 2.)).sum()))
    return data, summary


def extra_runs(run, root, frozen_data):
    """新的三种子候选使用与训练器一致的原生证据，不由目录名推断算法。"""
    run = run.resolve()
    require(run.is_relative_to((root / NODE / "02_运行产物").resolve()), "附加候选不在 N21 正式运行目录")
    index = read(run / "evidence_index.json")
    meta, status = (read(verified(run / name, index[name])) for name in ("manifest.json", "status.json"))
    require(status["status"] == "completed" and status["requested_seeds"] == list(SEEDS)
            and meta["run_id"] == status["run_id"] == run.name, "附加运行未完成三个冻结种子或身份有误")
    require(meta["contract"]["data"] == frozen_data, "附加运行的数据身份与原矩阵不一致")
    recipe = meta["contract"]["recipe"]
    require((recipe["future_steps"], recipe["num_modes"], recipe.get("future_dt_s", .1)) == (50, 6, .1),
            "附加候选的时域、模式数或时间格不同")
    for key in ("comparison_arm", "decoder", "future_dt_s", "schedule_kind", "learning_rate", "endpoint_loss_weight"):
        if key in recipe or key in meta["config"]:
            require(key in recipe and key in meta["config"] and recipe[key] == meta["config"][key],
                    f"附加运行的配方字段 {key} 与清单不符")
    if recipe.get("comparison_arm") == "endpoint_supervision":
        expected = {"decoder":"velocity_residual", "future_dt_s":.1, "schedule_kind":"constant",
                    "learning_rate":.0003, "endpoint_loss_weight":.25}
        require(all(recipe.get(k) == v for k, v in expected.items()), "追加终点监督的冻结配方不符")
    runs = []
    for seed in SEEDS:
        folder = run / f"seed_{seed}"
        hashes = {f: index[f"seed_{seed}/{f}"] for f in FILES}
        result = read(verified(folder / "result.json", hashes["result.json"]))
        require(result["status"] == "completed" and result["seed"] == seed and result["checkpoint_reload_equal"],
                "附加候选种子身份或最佳权重复核有误")
        for file, field in (("best.pt", "best_sha256"), ("per_agent_metrics.csv", "per_agent_sha256"),
                            ("validation_predictions.npz", "predictions_sha256")):
            require(hashes[file] == result[field], "附加运行与种子结果的证据 SHA 不符")
        runs.append({"arm": run.name, "seed": seed, "directory": str(folder), "metrics":result["metrics"],
                     "source_sha256":hashes, "recipe":recipe, "run_manifest_sha256":index["manifest.json"],
                     "run_index_sha256":sha256(run / "evidence_index.json")})
    return runs


def aggregate(parts):
    require([r["seed"] for r in parts] == list(SEEDS) and len({r["targets"] for r in parts}) == 1,
            "每组需要相同分母和顺序为 17、29、43 的三份独立结果")
    denom = sum(r["targets"] for r in parts)
    return {"unique_targets": parts[0]["targets"], "target_seed_pairs": denom,
            "five_s_bins_target_seed_pairs": np.sum([r["five_s_bins"] for r in parts], axis=0).tolist(),
            "horizons": {str(t): {head: {
                "miss_target_seed_pairs": sum(r["horizons"][str(t)][head]["miss"] for r in parts),
                "mean_seed_miss_rate": float(np.mean([r["horizons"][str(t)][head]["miss_rate"] for r in parts])),
                "mean_seed_FDE_m": float(np.mean([r["horizons"][str(t)][head]["mean_FDE_m"] for r in parts]))}
                for head in ("top1", "oracle6")} for t in HORIZONS},
            "direction_groups": {g: {"unique_targets": parts[0]["groups"][g]["targets"],
                 "target_seed_pairs": sum(r["groups"][g]["targets"] for r in parts),
                 "miss_target_seed_pairs": sum(r["groups"][g]["miss"] for r in parts)} for g in parts[0]["groups"]}}


def figures(out, result, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    images = []
    def save(fig, name):
        for ext in ("png", "svg"):
            f = out / (name + "." + ext)
            fig.savefig(f, dpi=150)
            images.append({"file": f.name, "sha256": sha256(f)})
        plt.close(fig)
    labels = {arm: stats.get("display_name", LABELS.get(arm, arm)) for arm, stats in result["summary"].items()}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for arm, stats in result["summary"].items():
        for head, ls, marker, name in (("top1", "--", "x", "最高概率"), ("oracle6", "-", "o", "六选一")):
            a.plot(HORIZONS, [100 * stats["horizons"][str(t)][head]["mean_seed_miss_rate"] for t in HORIZONS],
                   ls=ls, marker=marker, label=labels[arm] + " · " + name)
        vals = np.array(stats["five_s_bins_target_seed_pairs"]) / stats["target_seed_pairs"] * 100.
        start = 0.
        for value, color, label in zip(vals, ("#529185", "#dfbf73", "#d98957", "#a74942"),
                                       ("≤2", "(2,3]", "(3,5]", ">5")):
            b.barh(labels[arm], value, left=start, color=color,
                   label=label+" 米" if arm == "gru" else None)
            start += value
    a.set(xticks=HORIZONS, xlabel="距预测起点（秒）", ylabel="终点误差 > 2 米（%）", title="按预登记时刻独立评分")
    b.set(xlabel="全部目标 × 种子（%）", title="五秒六选一终点误差分布", xlim=(0, 100))
    a.legend(fontsize=8); b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5,-.15), ncols=4)
    fig.suptitle(f"TFD 模型验证集 · {result['validation_targets']:,} 个目标 × 三个种子")
    save(fig, "分时域漏预测率与五秒终点分布")
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    names = ("chord_below_30deg", "chord_at_least_30deg", "chord_unavailable")
    for arm, stats in result["summary"].items():
        groups = [stats["direction_groups"][name] for name in names]
        rates = [100 * g["miss_target_seed_pairs"] / g["target_seed_pairs"]
                 if g["target_seed_pairs"] else np.nan for g in groups]
        ax.plot(range(3), rates, marker="o", linewidth=0, markersize=8, label=labels[arm])
    counts = result["summary"]["gru"]["direction_groups"]
    ax.set(xticks=range(3), xticklabels=[f"{label}\n{counts[name]['unique_targets']:,} 个目标"
           for name, label in zip(names, ("弦角 < 30°", "弦角 ≥ 30°", "弦角不可评"))],
           ylim=(0, 100), ylabel="五秒六选一终点漏预测率（%）",
           title="预测起点速度方向与真实五秒位移方向 · 三种子均值")
    ax.legend(); ax.grid(axis="y", alpha=.2)
    save(fig, "五秒终点漏预测与运动方向分组")
    if cases:
        fig, axes = plt.subplots(len(cases), 1, figsize=(8, 4*len(cases)), layout="constrained", squeeze=False)
        for ax, case in zip(axes.flat, cases):
            for m, xy in enumerate(case["modes_m"]):
                top = m == case["top_mode"]
                ax.plot(*np.asarray(xy).T, color="#b46737" if top else "#b0b7b8", lw=2 if top else 1,
                        label="最高概率" if top else None)
            for name, label, color in (("history_m", "历史", "#416f83"), ("truth_m", "真实未来", "black")):
                ax.plot(*np.asarray(case[name]).T, color=color, label=label)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set(xlabel="沿 N04 坐标轴 x（米）", ylabel="y（米）",
                   title=f"{labels[case['arm']]} · seed17 · 原序首个五秒误差 > 5 米 · {case['key']['track_id']}")
            ax.legend()
        save(fig, "五秒长尾目标的六条候选与真实轨迹")
    publish(out / "图表来源与哈希.json", {"sources": {name: sha256(out / name) for name in (REPORT, ROWS, CASES)},
                                      "labels": labels, "outputs": images})


def audit(root, extras, out):
    comparison = read(verified(root / COMPARISON, COMPARISON_SHA))
    matrix_path = verified(root / MATRIX / "TFD验证矩阵.json", MATRIX_SHA)
    require(comparison["matrix_sha256"] == MATRIX_SHA, "基础对照与原矩阵身份不同")
    runs = [r for r in read(matrix_path)["runs"] if r["arm"] == "gru"]
    gru_dir = relocated(root, runs[0]["directory"]).parent
    keys, truth = reference(gru_dir)
    with np.load(gru_dir / "model_val_cache.npz", allow_pickle=False) as raw:
        origin = raw["anchor_position"]
    run_manifest = verified(root / MATRIX / "manifest.json", "4d5f520a728895be26974d783858025a430a862fd12ef53c0c90493bff9a5a97")
    frozen = read(run_manifest)["contract"]["data"]
    cache = relocated(root, frozen["cache"])
    manifest = read(verified(cache / "manifest.json", frozen["manifest_sha256"]))
    require(manifest["data_sha256"] == frozen["cache_sha256"] == CACHE_SHA, "验证缓存身份变化")
    assets = manifest["identity"]["assets"]
    sources = {str(root / COMPARISON): COMPARISON_SHA, str(matrix_path): MATRIX_SHA,
               str(run_manifest): sha256(run_manifest), str(cache / "manifest.json"): frozen["manifest_sha256"]}
    for path in (gru_dir / "model_val_cache.npz", gru_dir / "model_val_targets.json", Path(__file__)):
        sources[str(path)] = sha256(path)
    for file in ("model_val/dynamics.npy", "model_val/known_bits.npy", "model_val/逐场独立源及配对索引.jsonl"):
        sources[str(verified(cache / file, assets[file]))] = assets[file]
    with (cache / "model_val/逐场独立源及配对索引.jsonl").open(encoding="utf-8") as stream:
        for i, (line, key) in enumerate(zip(stream, keys, strict=True)):
            entry = json.loads(line)
            require(entry["index"] == i and entry["vehicle_file"] == key["source_file"]
                    and entry["actor_ids"][0] == str(key["track_id"]), "方向缓存的原始目标身份或顺序不同")
    dyn = np.load(cache / "model_val/dynamics.npy", mmap_mode="r")
    bits = np.load(cache / "model_val/known_bits.npy", mmap_mode="r")
    require(len(dyn) == len(bits) == len(keys), "方向缓存分母与验证目标有差异")
    require(((bits[:, 0, :, 0] & 3) == 3).all(), "长尾案例需要完整的五秒目标历史")
    full_velocity = (bits[:, 0, -1, 0] & 12) == 12
    motion = directions(origin, truth, dyn[:, 0, -1, 0, 2:4].astype(float), full_velocity)
    runs.extend(r for r in comparison["runs"] if r["arm"] == "velocity_residual")
    base_dirs = {relocated(root, r["directory"]).parent for r in runs}
    for path in extras:
        require(path.resolve() not in base_dirs, "候选目录重复")
        base_dirs.add(path.resolve())
        runs.extend(extra_runs(path, root, frozen))
    parts, cases = {}, []
    with (out / ROWS).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        for run_no, row in enumerate(runs):
            arm, seed = row["arm"], row["seed"]
            folder = relocated(root, row["directory"])
            for file in FILES:
                expected = row["source_sha256"][file]
                sources[str(verified(folder / file, expected))] = expected
            with np.load(folder / "validation_predictions.npz", allow_pickle=False) as raw:
                pred, logits = raw["predictions"].astype(float, copy=False), raw["logits"]
            score = score_arrays(keys, truth, pred, logits, table(folder / "per_agent_metrics.csv"))
            compare_scalars(score["overall"], row["metrics"]["overall"])
            data, stats = diagnose(pred, logits, truth, motion)
            require(stats["horizons"]["5"]["oracle6"]["miss"] == score["overall"]["misses"], "五秒漏预测与原评分不符")
            stats.update(seed=seed, run=str(folder), recipe=row.get("recipe", row.get("config")),
                         source_sha256={k:row["source_sha256"][k] for k in FILES})
            parts.setdefault(arm, []).append(stats)
            if run_no == 0:
                writer.writerow(("arm", "seed", "index", *DATA_FIELDS, *data))
            for i, key in enumerate(keys):
                writer.writerow((arm, seed, i, *(key[k] for k in DATA_FIELDS),
                                 *(v[i] if np.isfinite(v[i]) else "" for v in data.values())))
            tails = np.flatnonzero(data["oracle6_5s_m"] > 5.)
            if seed == 17 and len(tails):
                i = int(tails[0])
                seen = (bits[i, 0, :, 0] & 3) == 3
                cases.append({"arm":arm, "seed":seed, "index":i, "key":keys[i], "origin_m":origin[i].tolist(),
                              "top_mode":int(data["top_mode"][i]), "best_end_mode":int(data["best_FDE_mode"][i]),
                              "logits":logits[i].tolist(), "minFDE_m":float(data["oracle6_5s_m"][i]),
                              "history_m":dyn[i, 0, seen, 0, :2].tolist(), "truth_m":(truth[i]-origin[i]).tolist(),
                              "modes_m":(pred[i]-origin[i]).tolist()})
    result = {"status":"verified", "run_id":out.name, "role":"TFD model_val", "validation_targets":len(keys),
              "seeds":list(SEEDS), "source_sha256":sources, "per_seed":parts,
              "summary":{arm:aggregate(rows) for arm, rows in parts.items()},
              "definitions":{"horizons_s":HORIZONS, "primary_horizon_s":5, "miss":"端距严格大于 2 米；各时刻六选一允许不同赢家",
               "top1":"最高 logit 模式；并列按原索引", "oracle6":"六条合法预测中最小端距，真实未来只供离线评分",
               "bins_m":["≤2","(2,3]","(3,5]",">5"], "quantiles_percent":QUANTILES,
               "direction":"末点最优误差按锚点速度方向分解。已知速率至少1 m/s才有方向，横向正为左；未知不计方向分母",
               "chord":"锚点速度≥1 m/s 且五秒真位移≥5 m，比较弦方向与初速度，角度≥30°单列。其余仍进总体",
               "diversity":"每个目标的6个末点共有15对。先按目标取中位数或最大值，再在同seed全部目标取中位数",
               "long_tail_case":"各模型seed17从原目标顺序中取首个六选一端距>5 m 的案例；相对米制坐标",
               "denominators":"每个种子覆盖同一组独立目标；跨种子合计的单位为目标×种子"}}
    for arm, rows in parts.items():
        key = (rows[0]["recipe"] or {}).get("comparison_arm", arm)
        result["summary"][arm]["display_name"] = LABELS.get(key, key)
    publish(out / CASES, cases)
    publish(out / REPORT, result)
    figures(out, result, cases)
    publish(out / "诊断产物与哈希.json", {p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    p.add_argument("--candidate-run", type=Path, action="append", default=[], help="附加已完成三种子的 N21 原生预测运行目录")
    args = p.parse_args(argv)
    root = args.dataset_root.resolve()
    location = root / NODE / "03_验收证据" / ("n21_endpoint_misses_" + uuid4().hex)
    location.mkdir(parents=True, exist_ok=False)
    print(location, flush=True)
    try:
        result = audit(root, [p if p.is_absolute() else root / p for p in args.candidate_run], location)
    except Exception as exc:
        publish(location / "诊断失败.json", {"status":"failed", "error":repr(exc)})
        raise
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
