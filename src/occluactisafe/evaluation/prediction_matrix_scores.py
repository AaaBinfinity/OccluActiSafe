"""在 N07 冻结的目标、坐标和未来掩码上独立评分 TFD 预测矩阵。"""
import csv
import statistics

import numpy as np

from .hivt_result_audit import (ERRORS, N07_SHA, SEEDS, compare_scalars, identity, mode_metrics,
                                read, require, summarize, table)
from occluactisafe.prediction.evaluate import sha256


METRICS = (*ERRORS, "MissRate")
CV_CLASSES = {"VEHICLE": 0, "PEDESTRIAN": 1, "BICYCLE": 2, "OTHER": 3}


def verified(path, digest):
    require(sha256(path) == digest, f"冻结文件 SHA-256 不符：{path}")
    return path


def reference(n07):
    for name in ("model_val_targets.json", "model_val_cache.npz"):
        verified(n07 / name, N07_SHA[name])
    keys = read(n07 / "model_val_targets.json")
    with np.load(n07 / "model_val_cache.npz", allow_pickle=False) as raw:
        truth = raw["truth"]
        mask = raw["future_mask"]
    require(len(keys) == len(set(map(identity, keys))) == 11808, "验证目标重复或不完整")
    require(truth.shape == (len(keys), 50, 2) and mask.shape == truth.shape[:2] and mask.all(),
            "冻结未来坐标或监督掩码不完整")
    return keys, truth


def cv_archive(path, keys, excluded):
    """按文件/对象/0.1秒格连接既有 CV 的长表，拒绝重复、错时刻和漏行。"""
    ids = {(k["source_file"], str(k["track_id"])): i for i, k in enumerate(keys)}
    require(len(ids) == len(keys), "CV 文件内目标身份不唯一")
    pred = np.full((len(keys), 1, 50, 2), np.nan)
    visited = np.zeros((len(keys), 50), bool)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            pair = (row["source_file"], row["track_id"])
            if pair in excluded:
                continue
            i = ids[pair]
            time = float(row["relative_time_s"])
            t = round(time * 10) - 1
            require(0 <= t < 50 and abs(time - (t + 1) / 10) <= 1e-8
                    and row["mode"] == "0" and row["prediction_valid"] == "True"
                    and not visited[i, t], "CV 预测的时刻、有效性或唯一性不符")
            pred[i, 0, t] = (float(row["local_x_m"]), float(row["local_y_m"]))
            visited[i, t] = True
    require(visited.all(), "CV 预测缺失")
    return pred, np.zeros((len(keys), 1))


def score_arrays(keys, truth, pred, logits, rows, *, cv=False, strata=None):
    require(len(rows) == len(keys) and pred.shape == (len(keys), 1 if cv else 6, 50, 2),
            "目标数、预测模态或输出时域不同")
    if cv:
        mapped = {identity({**row, "category": CV_CLASSES[row["category"]]}): row for row in rows}
        require(len(mapped) == len(keys), "CV 目标身份重复")
        rows = [mapped[identity(k)] for k in keys]
    else:
        require(list(map(identity, rows)) == list(map(identity, keys)), "逐目标四字段身份不同")
    require(all(row["status"] == "scored" and int(row["valid_steps"]) == 50 for row in rows),
            "模型验证有缺失目标或未来")
    values, _ = mode_metrics(pred, logits, truth)
    for name in ERRORS:
        require(np.allclose(values[name], [float(r[name]) for r in rows], atol=1e-9, rtol=0),
                f"独立复算与逐目标 {name} 不符")
    require(all(row["miss"] == str(bool(v)) for row, v in zip(rows, values["miss"])), "逐目标 MissRate 不符")
    cat = np.array([k["category"] for k in keys])
    return {"overall": summarize(values, np.ones(len(keys), bool)),
            "categories": {str(c): summarize(values, cat == c) for c in sorted(set(cat))},
            "strata": {key: summarize(values, mask) for key, mask in (strata or {}).items() if mask.any()}}


def score_learned(seed_dir, keys, truth, strata=None):
    with np.load(seed_dir / "validation_predictions.npz", allow_pickle=False) as raw:
        scores = score_arrays(keys, truth, raw["predictions"], raw["logits"],
                              table(seed_dir / "per_agent_metrics.csv"), strata=strata)
    result = read(seed_dir / "result.json")
    require(result["status"] == "completed" and result["checkpoint_reload_equal"], "训练未正常收尾或未重载最佳权重")
    compare_scalars(scores["overall"], result["metrics"]["overall"])
    require(scores["categories"].keys() == result["metrics"]["categories"].keys(), "类别集合不同")
    for category, detail in scores["categories"].items():
        compare_scalars(detail, result["metrics"]["categories"][category])
    return scores


def dispersion(runs):
    """学习模型以三个 seed 等权计算均值和样本标准差；确定性 CV 只有一次。"""
    expected = [None] if len(runs) == 1 and runs[0]["arm"] == "cv" else list(SEEDS)
    require([r["seed"] for r in runs] == expected, "种子缺失、重复或未按冻结顺序")
    scopes = ["overall", *runs[0]["metrics"]["categories"], *runs[0]["metrics"]["strata"]]
    result = {}
    for scope in scopes:
        parts = [r["metrics"]["overall"] if scope == "overall" else
                 (r["metrics"]["categories"] | r["metrics"]["strata"])[scope] for r in runs]
        n = parts[0]["targets"]
        require(all(a["targets"] == a["scored"] == a["MissRate_denominator"] == n for a in parts),
                "各模型/种子分母不一致")
        result[scope] = {"validation_targets_per_seed": n, "independent_seeds": len(runs) if expected[0] else 0}
        for name in METRICS:
            values = [a[name] for a in parts]
            result[scope][name] = {"mean": statistics.mean(values),
                                   "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                                   "raw": values}
    return result
