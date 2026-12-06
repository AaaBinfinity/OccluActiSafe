"""复算 N21 解码器开发对照。IDE 默认分析冻结模型验证集，--read-only 只输出诊断。"""
import argparse
import contextlib
import csv
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from occluactisafe.evaluation.hivt_result_audit import (ERRORS, SEEDS, audit_updates, compare_scalars,
                                                        identity, mode_metrics, read, require, table)
from occluactisafe.evaluation.prediction_matrix_scores import (METRICS, cv_archive, dispersion, reference,
                                                              score_arrays, verified)
from occluactisafe.experiments.prediction_matrix import measurement_groups, publish, read_config
from occluactisafe.experiments.prediction_matrix_baselines import ledger
from occluactisafe.prediction.evaluate import sha256
from occluactisafe.prediction.rc_data import RCData


MATRIX = Path("artifacts/节点资料/N22_预测模型统一比较/02_运行产物/n22_tfd_matrix_88a8f1c777744e449752b567d1c50eae")
MATRIX_SHA = "707f37cf1cf88ac736b9cf21a851d70ee7b87c52855e9b7a9c0c00d0343fd6f9"
CACHE_SHA = "8b199534fd808a6435cfe6752de4f2242d920e3c2f0b66f5ffe7c41a6257eafe"
DECODERS = {"constant_lr": "direct", "incremental": "incremental", "velocity_residual": "velocity_residual"}
CANDIDATES = tuple(DECODERS)
BASELINES = ("cv", "gru", "hivt", "full")
LABELS = {"cv": "恒速 CV", "gru": "GRU", "hivt": "官方 HiVT", "full": "原 RC-STGT",
          "constant_lr": "固定学习率", "incremental": "增量解码", "velocity_residual": "速度残差"}
DATA_FIELDS = ("source_file", "group_id", "track_id", "category")


def relocated(root, original):
    original = str(original).replace("\\", "/")
    require("/artifacts/" in original, "原证据目录缺少硬盘 artifacts 定位")
    artifacts = (root / "artifacts").resolve()
    folder = (artifacts / original.split("/artifacts/", 1)[1]).resolve()
    require(folder.is_relative_to(artifacts), "证据目录越界")
    return folder


def candidate_rows(directory, base_contract):
    meta = read(directory / "manifest.json")
    status = read(directory / "status.json")
    arm = meta["config"]["comparison_arm"]
    require(arm in CANDIDATES and status["status"] == "completed" and status["requested_seeds"] == list(SEEDS),
            "候选须是已完成的单臂三种子运行")
    require(meta["run_id"] == status["run_id"] == directory.name, "候选任务身份不一致")
    contract = meta["contract"]
    expected = {"comparison_arm": arm, "schedule_kind": "constant", "decoder": DECODERS[arm],
                "future_dt_s": .1, "learning_rate": .0003}
    for field, value in expected.items():
        require(meta["config"].get(field) == value and contract["recipe"].get(field) == value,
                f"候选实验臂的 config 或 contract.recipe.{field} 与冻结协议不一致")
    require(contract["data"]["cache_sha256"] == CACHE_SHA and
            all(contract["data"][f] == base_contract["data"][f]
                for f in ("train_targets", "validation_targets", "manifest_sha256", "inherited_data")),
            "候选训练集、验证集或底层缓存与冻结矩阵不一致")
    require(contract["budget"] == base_contract["budget"], "候选训练预算不同")
    for key in ("historical_steps", "future_steps", "num_modes", "epochs", "batch_size", "microbatch_size",
                "weight_decay", "gradient_clip", "hidden_dim", "attention_heads", "ffn_dim", "temporal_layers",
                "spatial_layers", "map_features", "neighbor_radius_m", "dropout"):
        require(contract["recipe"][key] == base_contract["recipe"][key], f"候选的 {key} 不同")
    files = read(directory / "evidence_index.json")
    for name in ("manifest.json", "status.json", "environment.json"):
        verified(directory / name, files[name])
    rows = []
    for seed in SEEDS:
        folder = directory / f"seed_{seed}"
        source = {file: files[f"seed_{seed}/{file}"] for file in
                  ("result.json", "validation_predictions.npz", "per_agent_metrics.csv", "best.pt", "latest.pt",
                   "step_metrics.csv", "epoch_metrics.csv")}
        for file, expected in source.items():
            verified(folder / file, expected)
        result = read(folder / "result.json")
        require(result["status"] == "completed" and result["checkpoint_reload_equal"] and
                (result["epochs"], result["steps"], result["seed"]) == (3, 1239, seed), "候选未完成冻结训练")
        for file, field in (("best.pt", "best_sha256"), ("latest.pt", "latest_sha256"),
                            ("validation_predictions.npz", "predictions_sha256"), ("per_agent_metrics.csv", "per_agent_sha256")):
            require(source[file] == result[field], f"{file} 与结果回执不同")
        trace = audit_updates(table(folder / "step_metrics.csv"), seed, 26413, 3, 64, .0003, contract["budget"])
        require(trace["step_log_prefix_sha256"] == result["step_log_prefix_sha256"]
                and trace["target_exposures"] == 79239, "实际样本次序、曝光或固定学习率不符")
        budgets = contract["budget"]
        require(0 < result["peak_reserved_bytes"] <= budgets["max_gpu_allocator_mib"] * 1024**2
                and 0 < result["wall_seconds"] <= budgets["max_wall_seconds"], "超出单项训练资源预算")
        rows.append({"arm": arm, "seed": seed, "directory": str(folder), "source_sha256": source,
                     "metrics": result["metrics"], "parameters": result["parameters"], "resources": {
                         "wall_seconds": result["wall_seconds"], "peak_reserved_bytes": result["peak_reserved_bytes"],
                         "updates": trace}, "config": meta["config"], "run_source": meta["source"],
                     "run_manifest_sha256": files["manifest.json"], "run_index_sha256": sha256(directory / "evidence_index.json")})
    require([x["seed"] for x in status["results"]] == list(SEEDS), "任务回执缺种子或顺序不同")
    return rows


def raw_forecasts(root, row, keys):
    directory = relocated(root, row["directory"])
    sources = row["source_sha256"]
    for name in sources:
        verified(directory / name, sources[name])
    rows = table(directory / "per_agent_metrics.csv")
    if row["arm"] == "cv":
        excluded = {(r["source_file"], r["track_id"]) for r in rows if r["eligible"] == "False" and r["status"] == "ineligible"}
        rows = [r for r in rows if r["eligible"] == "True"]
        pred, logits = cv_archive(directory / "predictions.csv", keys, excluded)
    else:
        with np.load(directory / "validation_predictions.npz", allow_pickle=False) as raw:
            pred, logits = raw["predictions"], raw["logits"]
    return pred, logits, rows


def failure_ids(values, gru):
    """固定按身份原序拆解案例。漏判及最差配对可以落在同一目标上。"""
    delta = values["minADE_m"] - gru["minADE_m"]
    chosen = {}
    for reason, select in (("原序首个自身漏预测", values["miss"]),
                           ("原序首个自身漏而同种子GRU命中", values["miss"] & ~gru["miss"])):
        which = np.flatnonzero(select)
        if len(which):
            chosen.setdefault(int(which[0]), []).append(reason)
    if np.any(delta > 0):
        chosen.setdefault(int(np.argmax(delta)), []).append("相对同种子GRU的最大minADE退化")
    return chosen


def compare_groups(summary, baseline):
    differences = {}
    for scope, detail in summary.items():
        if not scope.startswith("physical:"):
            continue
        ref = baseline[scope]
        require(detail["validation_targets_per_seed"] == ref["validation_targets_per_seed"], "物理组分母不同")
        delta = {k: detail[k]["mean"] - ref[k]["mean"] for k in METRICS}
        by_seed = []
        if detail["independent_seeds"] == len(SEEDS):
            for i, seed in enumerate(SEEDS):
                by_seed.append({"seed": seed, **{k: detail[k]["raw"][i]-ref[k]["raw"][i] for k in METRICS}})
        differences[scope.removeprefix("physical:")] = {"targets": detail["validation_targets_per_seed"],
            "delta_mean_minus_gru": delta, "paired_seed_deltas": by_seed}
    return differences


def figures(out, result, cases, sources):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    files = []
    def save(fig, name):
        for ext in ("png", "svg"):
            f = out / (name + "." + ext)
            fig.savefig(f, dpi=150)
            files.append({"file": f.name, "sha256": sha256(f)})
        plt.close(fig)
    summary = result["summary"]
    labels = list(summary)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, metric in zip(axes, ("minADE_m", "minFDE_m", "MissRate")):
        scale = 100 if metric == "MissRate" else 1
        for i, arm in enumerate(labels):
            m = summary[arm]["overall"][metric]
            ax.scatter(scale*np.array(m["raw"]), np.full(len(m["raw"]), i)+np.linspace(-.1,.1,len(m["raw"])),
                       color="#c06b38", s=18, zorder=3)
            ax.errorbar(scale*m["mean"], i, xerr=None if m["sample_sd"] is None else scale*m["sample_sd"],
                        color="#205671", fmt="D", capsize=3, markersize=5)
        ax.set_yticks(range(len(labels)), [LABELS[a] for a in labels])
        ax.invert_yaxis()
        ax.set_xlabel("终点漏预测率（%）" if metric == "MissRate" else metric[:-2]+"（米）")
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("TFD 模型验证集 11,808 个目标 · 三种子原值、均值与样本标准差")
    save(fig, "解码器与冻结基线的五秒验证误差")
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for arm in [a for a in summary if a not in ("cv","gru","hivt")]:
        groups = result["physical_groups_relative_to_gru"][arm]
        ax.plot(range(len(groups)), [g["delta_mean_minus_gru"]["minADE_m"] for g in groups.values()],
                marker="o", label=LABELS[arm])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(range(len(groups)),[k[:7]+"\n"+str(g["targets"])+"个" for k,g in groups.items()])
    ax.set(xlabel="物理组标识前七位及验证目标数",ylabel="三种子 minADE 差值（米，方法减 GRU）",
           title="七个物理验证组的同目标差值")
    ax.legend()
    save(fig, "七个物理组同目标相对GRU的误差")
    # 每个候选（无候选时用原RC），展示 seed17 的原序首个真实漏预测。
    arms = [a for a in CANDIDATES if a in summary] or ["full"]
    show = [next((c for c in cases if c["arm"] == a and c["seed"] == 17
                  and "原序首个自身漏预测" in c["reason"]), None) for a in arms]
    show = [c for c in show if c is not None]
    if show:
        fig, axes = plt.subplots(1, len(show), figsize=(max(6,5*len(show)),5.3), squeeze=False, layout="constrained")
        for ax, case in zip(axes[0], show):
            for key, label, color in (("history_m","实测历史",".6"),("future_m","实测未来","black"),
                                      ("top_m","该臂最高概率","#cb723d"),("gru_top_m","GRU最高概率","#225c82")):
                xy=np.array(case[key]); ax.plot(*xy.T,color=color,label=label)
            ax.scatter(0,0,color="black",s=14)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set(xlabel="相对锚点 x（米）",ylabel="相对锚点 y（米）",title=LABELS[case["arm"]]+" · "+case["key"]["track_id"])
            ax.legend(fontsize=8)
        fig.suptitle("原序首个六模态终点均偏离超过 2 米的目标 · seed 17")
        save(fig, "真实漏预测目标的历史与未来轨迹")
    publish(out/"图表来源与哈希.json", {"sources": sources, "outputs": files})


def audit(root, candidates=(), output=None):
    cfg = read_config()
    frozen = verified(root / MATRIX / "TFD验证矩阵.json", MATRIX_SHA)
    matrix = read(frozen)
    seed_rows = [dict(r) for r in matrix["runs"] if r["arm"] in BASELINES]
    arms = [*BASELINES]
    require(len(candidates) <= len(CANDIDATES), "最多三份候选运行")
    reference_dir, _ = ledger(root, cfg, "gru")
    keys, truth = reference(reference_dir)
    frozen_manifest = verified(root / MATRIX / "manifest.json", "4d5f520a728895be26974d783858025a430a862fd12ef53c0c90493bff9a5a97")
    frozen_contract = read(frozen_manifest)["contract"]
    require(frozen_contract["data"]["cache_sha256"] == CACHE_SHA, "冻结输入身份不同")
    cache = relocated(root, frozen_contract["data"]["cache"])
    verified(cache / "manifest.json", frozen_contract["data"]["manifest_sha256"])
    val = RCData(cache, "model_val")
    require(list(map(identity, val.keys)) == list(map(identity, keys))
            and np.array_equal(truth,val.labels(slice(None))[0]) and val.labels(slice(None))[1].all(),
            "验证顺序、未来或监督掩码不同")
    source_strata = measurement_groups(val, truth)
    groups = np.array([r["group_id"] for r in keys])
    strata = {**source_strata, **{"physical:"+g: groups == g for g in sorted(set(groups))}}
    require(len(set(groups)) == 7, "验证物理组有变")
    for run in candidates:
        require(run.resolve().is_relative_to((root/"artifacts").resolve()), "候选须位于本项目硬盘产物目录")
        new = candidate_rows(run, frozen_contract)
        arm = new[0]["arm"]
        require(arm not in arms, "重复候选臂")
        arms.append(arm)
        seed_rows.extend(new)
    gru, records, failures = {}, [], []
    ordered = [r for r in seed_rows if r["arm"] == "gru"] + [r for r in seed_rows if r["arm"] != "gru"]
    csv_name = "全部验证目标逐模型同种子原值.csv"
    with (output.joinpath(csv_name).open("x", encoding="utf-8-sig", newline="") if output else
          contextlib.nullcontext(None)) as stream:
        columns = ("arm","seed",*DATA_FIELDS,*ERRORS,"miss","top_mode","delta_minADE_m_vs_same_seed_gru",
                   "delta_FDE_m_vs_same_seed_gru")
        writer = csv.writer(stream) if stream else None
        if writer: writer.writerow(columns)
        for row in ordered:
            arm, seed = row["arm"], row["seed"]
            pred, logits, native = raw_forecasts(root, row, keys)
            scores = score_arrays(keys, truth, pred, logits, native, cv=arm=="cv", strata=strata)
            compare_scalars(scores["overall"], row["metrics"]["overall"])
            for scope in scores["categories"]:
                compare_scalars(scores["categories"][scope], row["metrics"]["categories"][scope])
            values,_ = mode_metrics(pred, logits, truth)
            top = logits.argmax(1)
            if arm == "gru":
                gru[seed] = (values, pred[np.arange(len(keys)), top])
            reference_values, gru_top = gru[seed] if seed is not None else (None, None)
            if writer:
                writer.writerows((arm,seed,*[k[f] for f in DATA_FIELDS],*[float(values[f][i]) for f in ERRORS],
                                  bool(values["miss"][i]),int(top[i]),
                                  float(values["minADE_m"][i]-reference_values["minADE_m"][i]) if seed is not None else None,
                                  float(values["FDE_m"][i]-reference_values["FDE_m"][i]) if seed is not None else None)
                                 for i,k in enumerate(keys))
            if seed is not None and arm != "gru":
                for i, reasons in failure_ids(values, reference_values).items():
                    scene = val.base.inputs([i]); origin = scene["target_origin"][0]
                    failures.append({"arm":arm,"seed":seed,"index":i,"key":keys[i],"reason":reasons,
                        "minADE_m":float(values["minADE_m"][i]),"gru_minADE_m":float(reference_values["minADE_m"][i]),
                        "miss":bool(values["miss"][i]),"gru_miss":bool(reference_values["miss"][i]),
                        "origin_n04_m":origin.tolist(),"history_m":scene["positions"][0,0].tolist(),
                        "future_m":(truth[i]-origin).tolist(),"top_m":(pred[i,top[i]]-origin).tolist(),
                        "gru_top_m":(gru_top[i]-origin).tolist(),"all_modes_m":(pred[i]-origin).tolist(),
                        "logits":logits[i].tolist()})
            records.append({**row, "metrics":scores})
    summary = {a:dispersion([r for r in records if r["arm"] == a]) for a in arms}
    context = {a:stats["overall"] for a,stats in matrix["summary"].items() if a not in BASELINES}
    pool = {**context, **{a:stats["overall"] for a,stats in summary.items()}}
    ranks = {metric: sorted(pool,key=lambda arm:pool[arm][metric]["mean"]) for metric in METRICS}
    latency = root / "artifacts/节点资料/N22_预测模型统一比较/03_验收证据/n22_tfd_latency_af5c1b673c41460291e0ee14d6620647/预测接口时延核验.json"
    latency_source = read(verified(latency, "f551c12acfcdc1c70eabb93859d0299090aebcc0c8c5611b9c16a177e91d2ee1"))
    require(latency_source["status"]=="verified" and latency_source["matrix_sha256"]==MATRIX_SHA,
            "既有时延报告未通过或对应不同矩阵")
    result = {"status":"verified","role":"TFD model_val","training_targets":26413,"validation_targets":len(keys),
              "physical_groups":7,"primary":"三种子平均minADE_m越低越优，五项指标分别报告",
              "candidate_count":len(candidates),"runs":records,"summary":summary,"frozen_other_ablations":context,
              "metric_ranking":ranks,"physical_groups_relative_to_gru":{a:compare_groups(summary[a],summary["gru"]) for a in arms},
              "frozen_batch1_latency":{"path":str(latency),"sha256":sha256(latency),"rows":latency_source["rows"]},
              "candidate_latency":"此入口未进行候选计时","matrix_sha256":MATRIX_SHA,
              "score_source_sha256":{str(f):sha256(f) for f in (frozen, cache/"manifest.json", reference_dir/"model_val_targets.json",
                  reference_dir/"model_val_cache.npz",Path(__file__).resolve(),REPO/"src/occluactisafe/evaluation/prediction_matrix_scores.py",
                  REPO/"src/occluactisafe/evaluation/hivt_result_audit.py")}}
    if output:
        report = output / "三种子解码器与冻结基线比较.json"; cases = output / "原序漏预测与最大退化案例.json"
        publish(report,result); publish(cases,failures)
        figures(output,result,failures,{p.name:sha256(p) for p in (report,cases,output/csv_name)})
        publish(output/"评分产物与哈希.json",{p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file()})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--candidate-run", type=Path, action="append", default=[])
    parser.add_argument("--read-only", action="store_true", help="不创建输出，只向终端打印独立复算汇总")
    args = parser.parse_args(argv)
    root = args.dataset_root.resolve()
    out = None
    if not args.read_only:
        out = root/"artifacts/节点资料/N21_可靠性时空图预测/03_验收证据"/("n21_decoder_comparison_"+uuid4().hex)
        out.mkdir(parents=True, exist_ok=False)
        print(out, flush=True)
    try:
        result = audit(root, [p.resolve() for p in args.candidate_run], out)
    except BaseException as exc:
        if out: publish(out/"评分失败.json", {"status":"failed","error":repr(exc)})
        raise
    console = {"status": result["status"], "validation_targets": result["validation_targets"],
               "mean": {a:{k:s["overall"][k]["mean"] for k in METRICS} for a,s in result["summary"].items()}}
    if args.read_only:
        console["paired_minADE_m_by_physical_group"] = {
            arm:{g:part["delta_mean_minus_gru"]["minADE_m"] for g,part in groups.items()}
            for arm,groups in result["physical_groups_relative_to_gru"].items() if arm != "gru"}
        console["metric_ranking_including_frozen_ablations"] = result["metric_ranking"]
    print(json.dumps(console, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
