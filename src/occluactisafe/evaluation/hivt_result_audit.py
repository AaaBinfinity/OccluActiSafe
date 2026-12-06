"""冻结 TFD 三种子输出的独立离线复核，不加载预测器或执行模型选择。"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from occluactisafe.prediction.hivt_data import HiVTData, file_sha


SEEDS = (17, 29, 43)
ERRORS = ("ADE_m", "FDE_m", "minADE_m", "minFDE_m")
KEY_FIELDS = ("source_file", "group_id", "track_id", "category")
CATEGORIES = {0: "车辆", 1: "行人", 2: "自行车类", 3: "其他"}
N07_SHA = {
    "model_val_targets.json": "4b1022c7b863b7fc0286864cadae6eca52ff37ac5e122aacec5f83dbad7990b2",
    "model_val_cache.npz": "abfd44b1f229c640c21bfb91040035bb2bab94619d93f283d67c871918a69c77",
    "train_targets.json": "fcab53cf22006bc008e6a638e550a70fad0d078c368d459f7b1dbe7b242b23fc",
    "seed_17/step_metrics.csv": "b9964f84980d3680a04665cfc43e00814b736afdb2f36b043f5b7b10928352a1",
    "seed_29/step_metrics.csv": "53df9a03733b1e331effe798cc0d565dd7ab19674a586a8e49dc891ee5898cce",
    "seed_43/step_metrics.csv": "47b7c828c3bbf554c43d73fd7641c52e8bf74c2ad1eecbe5321b582cbdbae548",
}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return (row["source_file"], row["group_id"], str(row["track_id"]), int(row["category"]))


def mode_metrics(pred, logits, truth):
    """N05 完整 50 点目标的独立向量化公式。各 min 指标可来自不同模式。"""
    pred, logits, truth = (np.asarray(arr, dtype=np.float64) for arr in (pred, logits, truth))
    if (pred.ndim != 4 or pred.shape[-1] != 2 or pred.shape[1] < 1 or pred.shape[2] < 1 or
            logits.shape != pred.shape[:2] or truth.shape != pred.shape[:1] + pred.shape[2:]):
        raise ValueError("独立评分的预测、目标或 logits 形状不一致")
    if not all(np.isfinite(arr).all() for arr in (pred, logits, truth)):
        raise ValueError("独立评分收到非有限坐标或模式 logit")
    delta = np.linalg.norm(pred - truth[:, None], axis=-1)
    ade, fde = delta.mean(axis=2), delta[:, :, -1]
    top = np.argmax(logits, axis=1)
    rows = np.arange(len(pred))
    weight = np.exp(logits - logits.max(axis=1, keepdims=True))
    weight /= weight.sum(axis=1, keepdims=True)
    return {"ADE_m": ade[rows, top], "FDE_m": fde[rows, top], "minADE_m": ade.min(axis=1),
            "minFDE_m": fde.min(axis=1), "miss": fde.min(axis=1) > 2.}, weight


def summarize(values, select):
    count = int(select.sum())
    require(count > 0, "空评分分母")
    misses = int(values["miss"][select].sum())
    return {"targets": count, "scored": count, "missing_prediction": 0, "no_labels": 0, "misses": misses,
            "MissRate_denominator": count, "MissRate": misses / count, "error_denominator": count,
            **{k: float(values[k][select].mean()) for k in ERRORS}}


def compare_scalars(actual, expected):
    require(set(actual) == set(expected), "指标字段不一致")
    for key, value in expected.items():
        if isinstance(value, int):
            require(actual[key] == value, f"分母不一致 {key}")
        else:
            require(math.isclose(actual[key], value, rel_tol=0, abs_tol=1e-9), f"汇总误差不一致 {key}")


def selection(categories, misses):
    tags = {}
    for cat in sorted(set(categories)):
        ids = np.flatnonzero(categories == cat)
        fail = ids[misses[ids]]
        tags.setdefault(int(ids[0]), []).append("该类原序首例")
        if fail.size:
            tags.setdefault(int(fail[0]), []).append("该类原序首个漏预测")
    return tags


def audit_updates(rows, seed, count, epochs, batch, lr, budget):
    """逐批重算冻结随机排列，同时检查实际资源读数。"""
    per_epoch = math.ceil(count / batch)
    require(len(rows) == epochs * per_epoch, "逐步更新数量不一致")
    trace = hashlib.sha256()
    peak = {"host_working_set_mib": 0., "gpu_reserved_mib": 0., "gpu_allocated_mib": 0.}
    last_time = -1.
    for e in range(epochs):
        order = np.random.default_rng(seed + e).permutation(count)
        for b in range(per_epoch):
            index = e * per_epoch + b
            row = rows[index]
            wanted = order[b * batch:(b + 1) * batch].tolist()
            require((int(row["global_step"]), int(row["epoch"]), int(row["batch_index"])) ==
                    (index + 1, e + 1, b + 1), "训练步序不一致")
            require(json.loads(row["batch_target_indices"]) == wanted and int(row["target_count"]) == len(wanted),
                    f"目标曝光缺失、重复或顺序不同：{seed}/{e+1}/{b+1}")
            expected_lr = lr(index + 1) if callable(lr) else lr
            require(math.isclose(float(row["learning_rate"]),expected_lr,rel_tol=0,abs_tol=1e-14),
                    "实测学习率偏离配方")
            for field, value in row.items():
                if field != "batch_target_indices":
                    require(math.isfinite(float(value)), f"缺少有限逐步记录 {field}")
            for key in peak:
                value = float(row[key])
                require(value > 0, f"缺少真实 GPU 或主机资源读数 {key}")
                peak[key] = max(peak[key], value)
            now = float(row["elapsed_seconds"])
            require(now >= last_time and float(row["step_seconds"]) > 0, "逐步耗时非法")
            last_time = now
            trace.update((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
    require(peak["host_working_set_mib"] <= budget["max_host_working_set_mib"] and
            peak["gpu_reserved_mib"] <= budget["max_gpu_allocator_mib"] and last_time <= budget["max_wall_seconds"],
            "实测资源超过预算")
    return {"optimizer_steps": len(rows), "target_exposures": count * epochs, "target_exposures_per_epoch": count,
            "final_batch_count": len(wanted), "step_log_prefix_sha256": trace.hexdigest(),
            "measured_step_maxima": peak, "last_logged_elapsed_s": last_time}


def audit_seed(seed_dir, seed, keys, independent_truth, val, cache, count, n07,
               *, training_cache_id=None, learning_rate=None):
    result = read(seed_dir / "result.json")
    run = seed_dir.parent
    manifest, env = read(run / "manifest.json"), read(run / "environment.json")
    contract = manifest["contract"]
    require(result["status"] == "completed" and (result["seed"], result["steps"], result["epochs"]) ==
            (seed, 1239, 3), "种子未完成原定训练")
    require(env["device"] == "cuda:0" and env["mode"] == "gpu_acceptance" and env["name"] == contract["environment"]["name"],
            "非原定 CUDA 验收环境")
    require(contract["data"]["cache_sha256"] == (training_cache_id or val.cache_sha256) and
            contract["data"]["manifest_sha256"] == file_sha(cache / "manifest.json"), "训练缓存身份不同")
    require((contract["data"]["train_targets"], contract["data"]["validation_targets"]) == (count, len(keys)),
            "训练回执的数据分母不符")
    recipe = contract["recipe"]
    require((recipe["epochs"], recipe["batch_size"], recipe["num_modes"], recipe["historical_steps"], recipe["future_steps"]) ==
            (3, 64, 6, 50, 50), "训练配方改变")
    verified = {}
    for file, key in (("validation_predictions.npz", "predictions_sha256"), ("per_agent_metrics.csv", "per_agent_sha256"),
                      ("best.pt", "best_sha256"), ("latest.pt", "latest_sha256")):
        verified[file] = file_sha(seed_dir / file)
        require(verified[file] == result[key], f"{file} 哈希不符")
    raw_steps = table(seed_dir / "step_metrics.csv")
    updates = audit_updates(raw_steps, seed, count, 3, 64,
                            recipe["learning_rate"] if learning_rate is None else learning_rate, contract["budget"])
    ref_steps = table(n07 / f"seed_{seed}" / "step_metrics.csv")
    require(len(ref_steps) == len(raw_steps), "N07 与 N20 实测更新次数不相同")
    for i,(previous,current) in enumerate(zip(ref_steps,raw_steps)):
        require(json.loads(previous["batch_target_indices"]) == json.loads(current["batch_target_indices"]),
                f"N07 和 N20 实测批次顺序不同：种子 {seed} 第 {i+1} 步")
    updates["n07_batches_with_identical_measured_order"] = len(ref_steps)
    if manifest.get("resume"):
        checkpoint = Path(manifest["resume"])
        old_result = read(checkpoint.parent / "result.json")
        prefix = table(checkpoint.parent / "step_metrics.csv")
        require(checkpoint.name == "latest.pt" and old_result["status"] == "paused" and
                old_result["seed"] == seed and file_sha(checkpoint) == old_result["latest_sha256"],
                "恢复来源或原中断的检查点 SHA 不符")
        require(len(prefix) == old_result["steps"] and prefix == raw_steps[:len(prefix)] and len(prefix) < len(raw_steps),
                "恢复点之前的逐步日志新增、丢失或改写")
        updates["resume"] = {"checkpoint_sha256": old_result["latest_sha256"], "prior_logged_updates": len(prefix),
                             "first_new_step": int(raw_steps[len(prefix)]["global_step"]),
                             "identical_inherited_target_exposures": sum(int(r["target_count"]) for r in prefix)}
    require(updates["step_log_prefix_sha256"] == result["step_log_prefix_sha256"], "逐步指标前缀哈希不同")
    require(0 < result["peak_allocated_bytes"] <= result["peak_reserved_bytes"] <=
            contract["budget"]["max_gpu_allocator_mib"] * 1024**2 and
            updates["last_logged_elapsed_s"] <= result["wall_seconds"] <= contract["budget"]["max_wall_seconds"],
            "峰值显存或累计墙钟不符")
    with np.load(seed_dir / "validation_predictions.npz", allow_pickle=False) as archive:
        predicted, logits = archive["predictions"], archive["logits"]
    require(predicted.shape == (len(keys), 6, 50, 2) and logits.shape == (len(keys), 6), "正式模式/时域不符")
    values, weights = mode_metrics(predicted, logits, independent_truth)
    origins = val.inputs(slice(None))["target_origin"]
    def displacement_quantiles(path, mode_logit):
        top = np.argmax(mode_logit, axis=1)
        lengths = np.linalg.norm(path[np.arange(len(top)), top, -1] - origins, axis=-1)
        return np.percentile(lengths,[25,50,75,95]).tolist()
    prior_pred = n07 / f"seed_{seed}/validation_predictions.npz"
    n07_files = read(n07 / "evidence_index.json")
    require(file_sha(prior_pred) == n07_files[f"seed_{seed}/validation_predictions.npz"], "N07 对照导出 SHA 不一致")
    with np.load(prior_pred, allow_pickle=False) as archive:
        prior_displacements = displacement_quantiles(archive["predictions"],archive["logits"])
    displacements = {"count":len(keys),"percentiles":[25,50,75,95],
        "ground_truth_m":np.percentile(np.linalg.norm(independent_truth[:,-1]-origins,axis=-1),[25,50,75,95]).tolist(),
        "hivt_top_mode_m":displacement_quantiles(predicted,logits),"n07_gru_top_mode_m":prior_displacements,
        "n07_prediction_sha256":n07_files[f"seed_{seed}/validation_predictions.npz"]}
    rows = table(seed_dir / "per_agent_metrics.csv")
    require(len(rows) == len(keys) and [identity(r) for r in rows] == [identity(k) for k in keys],
            "验证逐对象顺序或四项身份不一致")
    max_delta = dict.fromkeys(ERRORS, 0.)
    for field in ERRORS:
        from_csv = np.array([float(row[field]) for row in rows])
        max_delta[field] = float(np.max(np.abs(from_csv - values[field])))
        require(max_delta[field] <= 1e-9, f"逐目标 {field} 差异")
    require(all(int(row["valid_steps"]) == 50 and row["status"] == "scored" for row in rows), "完整目标评分不符")
    require(all(row["miss"] == str(bool(values["miss"][i])) for i, row in enumerate(rows)), "逐目标漏预测不符")
    categories = np.array([k["category"] for k in keys])
    groups = {str(key): summarize(values, categories == key) for key in sorted(set(categories))}
    overall = summarize(values, np.ones(len(keys), dtype=bool))
    compare_scalars(result["metrics"]["overall"], overall)
    require(set(groups) == set(result["metrics"]["categories"]), "验证类别缺失或新增")
    for key, metrics in groups.items():
        compare_scalars(result["metrics"]["categories"][key], metrics)
    epochs = table(seed_dir / "epoch_metrics.csv")
    require([(int(r["epoch"]), int(r["steps"]), int(r["scored"]), int(r["targets"])) for r in epochs] ==
            [(e, e * 413, len(keys), len(keys)) for e in range(1,4)], "逐轮验证分母或步数不一致")
    best = min(epochs, key=lambda r: float(r["minADE_m"]))
    for metric, score in overall.items():
        require(math.isclose(float(best[metric]), score, rel_tol=0, abs_tol=1e-9), "导出与选中轮验证不一致")
    examples = []
    selected = selection(categories, values["miss"])
    # 保留事先冻结的每类首例/首漏。另存首个命中作追加展示，与预登记案例分清。
    for category in sorted(set(categories)):
        hits = np.flatnonzero((categories == category) & ~values["miss"])
        if len(hits):
            selected.setdefault(int(hits[0]), []).append("补充原序首个命中")
    for i, tags in selected.items():
        history = val.inputs([i])
        origin = history["target_origin"][0]
        lanes = history["lane_mask"][0]
        examples.append({"index": i, "key": keys[i], "tags": tags, "seed": seed, "origin_n04_m": origin.tolist(),
            "axes": "N04 local axes, origin = target at last history", "dt_s": .1,
            "history_m": history["positions"][0,0].tolist(), "observed": history["observed"][0,0].tolist(),
            "truth_m": (independent_truth[i] - origin).tolist(), "modes_m": (predicted[i] - origin).tolist(),
            "logits": logits[i].tolist(), "probabilities": weights[i].tolist(),
            "top_mode_index": int(np.argmax(logits[i])), "lane_start_m": history["lane_positions"][0,lanes].tolist(),
            "lane_vectors_m": history["lane_vectors"][0,lanes].tolist(),
            "metrics": {k: bool(v[i]) if k == "miss" else float(v[i]) for k,v in values.items()}})
    return {"seed": seed, "run": str(run), "best_epoch": int(best["epoch"]), "raw_sha256": verified,
            "updates": updates, "peak_reserved_bytes": result["peak_reserved_bytes"], "wall_seconds": result["wall_seconds"],
            "parameters": result["parameters"], "max_abs_difference_per_target_m": max_delta,
            "metrics": {"overall": overall, "categories": groups}, "endpoint_displacements":displacements,
            "environment": contract["environment"],
            "contract": contract}, examples


def audit_results(seed_dirs, cache, n07):
    for name, expected in N07_SHA.items():
        require(file_sha(n07 / name) == expected, f"N07 权威身份不同：{name}")
    keys = read(n07 / "model_val_targets.json")
    train = read(n07 / "train_targets.json")
    require(len(keys) == len({identity(k) for k in keys}) == 11808 and len(train) == len({identity(k) for k in train}) ==
            26413, "N07 目标全集不符")
    require(not ({k["group_id"] for k in train} & {k["group_id"] for k in keys}), "N07 集合物理组交叉")
    val = HiVTData(cache, "model_val")
    require([identity(k) for k in val.keys] == [identity(k) for k in keys] and
            [identity(k) for k in HiVTData(cache, "train").keys] == [identity(k) for k in train],
            "N20 与独立 N07 的目标身份列表不一致")
    with np.load(n07 / "model_val_cache.npz", allow_pickle=False) as archive:
        truth, mask = archive["truth"], archive["future_mask"]
    exported, exported_mask = val.labels(slice(None))
    require(mask.dtype == bool and mask.shape == (len(keys),50) and mask.all() and np.array_equal(truth, exported)
            and np.array_equal(mask, exported_mask), "独立真值与导出监督不符")
    summaries, examples = {}, {}
    for seed in SEEDS:
        summaries[str(seed)], examples[str(seed)] = audit_seed(seed_dirs[seed], seed, keys, truth, val, cache, len(train), n07)
    # 路径或 run_id 可不同，同机三种子必备契约完全相同。
    contracts = [r["contract"] for r in summaries.values()]
    require(all(c == contracts[0] for c in contracts), "种子使用了不同任务契约")
    return {"status": "verified", "n07_files_sha256": N07_SHA, "cache_sha256": val.cache_sha256,
            "validation_target_occurrences_all_seeds": len(keys) * len(SEEDS),
            "training_target_exposures_all_seeds": len(train) * 3 * len(SEEDS), "seeds": summaries}, examples
