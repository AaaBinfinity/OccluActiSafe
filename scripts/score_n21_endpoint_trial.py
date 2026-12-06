"""独立复算 N21 终点监督实验。默认只读，--write 生成独立的中文报告与图集。"""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts.audit_n21_decoder_comparison import DATA_FIELDS, MATRIX_SHA, relocated
from scripts.audit_n21_endpoint_misses import COMPARISON, COMPARISON_SHA, NODE, directions, extra_runs
from occluactisafe.evaluation.hivt_result_audit import (ERRORS, SEEDS, audit_updates, compare_scalars,
                                                        identity, mode_metrics, read, require, table)
from occluactisafe.evaluation.prediction_matrix_scores import METRICS, dispersion, reference, score_arrays, verified
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.evaluate import sha256

ARM = "endpoint_supervision"
BASE = "velocity_residual"
ARMS = ("gru", BASE, ARM)
BASE_INDEX = "abff6cecfb29ad8b0a19744d2717a1049aa8b2efacab89421a32fcc6978eaf10"
REPORT = "终点监督三种子替换判定.json"
RAW = "逐目标三个模型五秒误差与漏预测.csv"
NAME = {"gru": "GRU", BASE: "原速度残差", ARM: "速度残差＋终点监督"}


def validate_recipe(candidate, baseline):
    fixed = dict(comparison_arm=ARM, decoder=BASE, schedule_kind="constant", future_dt_s=.1,
                 learning_rate=.0003, endpoint_loss_weight=.25)
    old_recipe = baseline["contract"]["recipe"]
    new_recipe = candidate["contract"]["recipe"]
    require(old_recipe["comparison_arm"] == BASE and new_recipe == {**old_recipe, **fixed},
            "候选配方必须与原速度残差相同，唯一干预为新增权重 .25 的终点监督")
    require(all(candidate["config"].get(k) == v for k, v in new_recipe.items()),
            "配置与检查点配方不一致")
    require(candidate["contract"]["data"] == baseline["contract"]["data"]
            and candidate["contract"]["budget"] == baseline["contract"]["budget"],
            "候选数据或资源预算有变")


def decision(candidate, baseline):
    require(candidate["validation_targets_per_seed"] == baseline["validation_targets_per_seed"] == 11808
            and candidate["independent_seeds"] == baseline["independent_seeds"] == 3, "替换判定分母不同")
    checks = {"lower_5s_MissRate": candidate["MissRate"]["mean"] < baseline["MissRate"]["mean"],
              "nonincreasing_minADE": candidate["minADE_m"]["mean"] <= baseline["minADE_m"]["mean"],
              "nonincreasing_minFDE": candidate["minFDE_m"]["mean"] <= baseline["minFDE_m"]["mean"]}
    return {"checks": checks, "replace_velocity_residual_for_TFD_development": all(checks.values()),
            "method": "三个种子的均值。五秒六选一终点误差严格大于2米记漏；三项须同时达到。"}


def loss_trace(rows):
    raw = np.asarray([float(r["endpoint_loss"]) for r in rows])
    total = np.asarray([float(r["loss"]) for r in rows])
    known = np.asarray([float(r["regression_loss"]) + float(r["classification_loss"]) for r in rows])
    require(np.isfinite(raw).all() and bool(len(raw)) and np.all(raw >= 0), "独立终点损失缺失或非法")
    rebuilt = known + .25 * raw
    require(np.allclose(total, rebuilt, rtol=1e-6, atol=1e-6), "逐步总损失与 .25 终点监督项不符")
    return {"steps": len(raw), "positive_steps": int((raw > 0).sum()), "min": float(raw.min()),
            "max": float(raw.max()), "mean": float(raw.mean()),
            "max_abs_loss_reconstruction_error": float(np.max(np.abs(total - rebuilt)))}


def inspect_training(folder, meta, keys, row):
    seed = row["seed"]
    index = read(folder.parent / "evidence_index.json")
    files = {k: verified(folder / k, index[f"seed_{seed}/{k}"]) for k in
             ("best.pt", "latest.pt", "step_metrics.csv", "epoch_metrics.csv", "result.json", "validation_predictions.npz")}
    scores = read(files["result.json"])
    require(scores["steps"] == 1239 and scores["epochs"] == 3 and scores["latest_sha256"] == sha256(files["latest.pt"]),
            "续点哈希或训练分母不同")
    steps = table(files["step_metrics.csv"])
    trace = audit_updates(steps, seed, 26413, 3, 64, .0003, meta["contract"]["budget"])
    require(trace["target_exposures"] == 79239 and trace["step_log_prefix_sha256"] == scores["step_log_prefix_sha256"],
            "冻结步次、曝光或逐步日志指纹不一致")
    budget = meta["contract"]["budget"]
    require(trace["last_logged_elapsed_s"] <= scores["wall_seconds"] <= budget["max_wall_seconds"]
            and 0 < scores["peak_allocated_bytes"] <= scores["peak_reserved_bytes"]
            <= budget["max_gpu_allocator_mib"] * 1024**2, "单种子训练结束时的资源或墙钟超限")
    epochs = table(files["epoch_metrics.csv"])
    require([(int(r["epoch"]), int(r["steps"]), int(r["scored"]), int(r["targets"])) for r in epochs]
            == [(j, j*413, 11808, 11808) for j in (1, 2, 3)], "逐轮验证分母不同")
    i = min(range(3), key=lambda j: float(epochs[j]["minADE_m"]))
    payload = torch.load(files["best.pt"], map_location="cpu", weights_only=True)
    progress = payload["progress"]
    require(payload["format_version"] == 1 and payload["contract"] == {**meta["contract"], "seed": seed}
            and (progress["epoch"], progress["steps"]) == (i+1, (i+1)*413), "best.pt 的种子、配方或最佳轮次不同")
    best_score = float(epochs[i]["minADE_m"])
    require(abs(progress["best_score"]-best_score) <= 1e-9
            and abs(scores["metrics"]["overall"]["minADE_m"]-best_score) <= 1e-9, "最佳权重与正式导出评分不同")
    with np.load(files["validation_predictions.npz"], allow_pickle=False) as arr:
        sample = {"first_target_keys": keys[:8], "count": 8,
                  "predictions_sha256": hashlib.sha256(arr["predictions"][:8].tobytes()).hexdigest(),
                  "logits_sha256": hashlib.sha256(arr["logits"][:8].tobytes()).hexdigest()}
    require(progress["best_replay_sample"] == scores["metrics"]["replay_sample"] == sample,
            "best.pt 的八个独立验证目标与导出不一致")
    return {"seed": seed, "best_epoch": i+1, "best_replay_sample": sample, "updates": trace,
            "endpoint_term": loss_trace(steps), "sha256": {k: sha256(p) for k, p in files.items()}}


def pair_counts(now, prior, selected):
    a, b = now["miss"][selected], prior["miss"][selected]
    return {"targets": len(a), "both_hit": int((~a & ~b).sum()), "both_missed": int((a & b).sum()),
            "newly_missed": int((a & ~b).sum()), "recovered": int((~a & b).sum()),
            "new_misses": int(a.sum()), "prior_misses": int(b.sum())}


def paired_scores(now, prior):
    require(set(now) == set(prior), "两个模型的分层集合不同")
    result = {}
    for key, part in now.items():
        ref = prior[key]
        n = part["validation_targets_per_seed"]
        require(n == ref["validation_targets_per_seed"]
                and part["independent_seeds"] == ref["independent_seeds"] == len(SEEDS), "三种子配对分母不同")
        result[key] = {"targets_per_seed": n, "target_seed_pairs": n * len(SEEDS),
                       "candidate_minus_reference": {metric: {
                           "mean": part[metric]["mean"] - ref[metric]["mean"],
                           "by_seed": {str(s): x-y for s, x, y in zip(SEEDS, part[metric]["raw"], ref[metric]["raw"], strict=True)}}
                           for metric in METRICS}}
    return result


def strata_for(root, data, keys, truth, refdir):
    cache = relocated(root, data["cache"])
    manifest = read(verified(cache / "manifest.json", data["manifest_sha256"]))
    require(manifest["data_sha256"] == data["cache_sha256"], "分层缓存身份不符")
    asset_hashes = manifest["identity"]["assets"]
    paths = [verified(cache / name, asset_hashes[name]) for name in
             ("model_val/dynamics.npy", "model_val/known_bits.npy", "model_val/逐场独立源及配对索引.jsonl")]
    with paths[2].open(encoding="utf-8") as f:
        for i, (line, k) in enumerate(zip(f, keys, strict=True)):
            entry = json.loads(line)
            require(entry["index"] == i and entry["vehicle_file"] == k["source_file"]
                    and entry["actor_ids"][0] == str(k["track_id"]), "转向分层缓存或原序不同")
    dyn, bits = (np.load(p, mmap_mode="r") for p in paths[:2])
    with np.load(refdir / "model_val_cache.npz", allow_pickle=False) as raw:
        origin = raw["anchor_position"]
    angle = directions(origin, truth, dyn[:, 0, -1, 0, 2:4].astype(float), (bits[:, 0, -1, 0] & 12) == 12)["angle"]
    groups = np.array([k["group_id"] for k in keys])
    require(len(np.unique(groups)) == 7, "物理组缺失")
    partition = {"physical:" + g: groups == g for g in np.unique(groups)}
    partition.update(chord_below_30deg=angle < 30., chord_at_least_30deg=angle >= 30., chord_unavailable=~np.isfinite(angle))
    return partition, angle, {str(p): sha256(p) for p in [cache / "manifest.json", *paths]}


def plot(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.3), layout="constrained")
    for ax, metric, label, scale in zip(axes, ("MissRate", "minADE_m", "minFDE_m"),
                                        ("五秒六模式漏预测率 (%)", "minADE (米)", "minFDE (米)"), (100, 1, 1)):
        points = np.asarray([summary[a]["overall"][metric]["raw"] for a in ARMS]) * scale
        for j, seed in enumerate(SEEDS):
            ax.plot(range(3), points[:, j], "o-", ms=4, label=f"seed {seed}")
        ax.set_xticks(range(3), [NAME[a] for a in ARMS], rotation=16)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("TFD 模型验证 · 每种子相同 11,808 个目标")
    files = []
    for ext in ("png", "svg"):
        p = out / ("终点监督替换条件与三种子原值." + ext)
        fig.savefig(p, dpi=160)
        files.append({"file": p.name, "sha256": sha256(p)})
    plt.close(fig)
    publish(out / "图表来源与哈希.json", {"sources": {k: sha256(out/k) for k in (REPORT, RAW)}, "outputs": files})


def score(root, trial, out=None):
    frozen = read(verified(root / COMPARISON, COMPARISON_SHA))
    require(frozen["matrix_sha256"] == MATRIX_SHA, "原参照使用不同验证矩阵")
    baseline = {a: [r for r in frozen["runs"] if r["arm"] == a] for a in ARMS[:2]}
    for records in baseline.values():
        require([r["seed"] for r in records] == list(SEEDS), "旧参照缺少规定种子")
    refdir = relocated(root, baseline["gru"][0]["directory"]).parent
    keys, truth = reference(refdir)
    prior = relocated(root, baseline[BASE][0]["directory"]).parent
    prior_index = read(verified(prior/"evidence_index.json", BASE_INDEX))
    old = read(verified(prior/"manifest.json", prior_index["manifest.json"]))
    candidate = extra_runs(trial, root, old["contract"]["data"])
    meta = read(verified(trial/"manifest.json", candidate[0]["run_manifest_sha256"]))
    validate_recipe(meta, old)
    require([r["seed"] for r in candidate] == list(SEEDS), "候选种子次序不同")
    baseline[ARM] = candidate
    masks, angle, sources = strata_for(root, old["contract"]["data"], keys, truth, refdir)
    sources.update({str(root/COMPARISON): COMPARISON_SHA, str(prior/"evidence_index.json"): BASE_INDEX,
                    str(trial/"evidence_index.json"): sha256(trial/"evidence_index.json"),
                    str(refdir/"model_val_targets.json"): sha256(refdir/"model_val_targets.json"),
                    str(refdir/"model_val_cache.npz"): sha256(refdir/"model_val_cache.npz")})
    all_scopes = {"overall": np.ones(len(keys), dtype=bool), **masks}
    records, training, pairs = {a: [] for a in ARMS}, [], []
    with ((out/RAW).open("x", encoding="utf-8-sig", newline="") if out else nullcontext(None)) as stream:
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(["seed", *DATA_FIELDS, "chord_angle_deg", *(f"{a}_{f}" for a in ARMS for f in (*ERRORS, "miss"))])
        for j, seed in enumerate(SEEDS):
            raw = {}
            for arm in ARMS:
                row = baseline[arm][j]
                folder = relocated(root, row["directory"])
                files = row["source_sha256"]
                for name in ("result.json", "validation_predictions.npz", "best.pt", "per_agent_metrics.csv"):
                    sources[str(verified(folder/name, files[name]))] = files[name]
                if arm == ARM:
                    training.append(inspect_training(folder, meta, keys, row))
                with np.load(folder/"validation_predictions.npz", allow_pickle=False) as arch:
                    pred, logits = arch["predictions"], arch["logits"]
                metrics = score_arrays(keys, truth, pred, logits, table(folder/"per_agent_metrics.csv"), strata=masks)
                compare_scalars(metrics["overall"], row["metrics"]["overall"])
                require(metrics["categories"].keys() == row["metrics"]["categories"].keys(), "类别集合不同")
                for c in metrics["categories"]:
                    compare_scalars(metrics["categories"][c], row["metrics"]["categories"][c])
                values, _ = mode_metrics(pred, logits, truth)
                raw[arm] = values
                records[arm].append({"arm": arm, "seed": seed, "directory": str(folder), "metrics": metrics})
            for ref in ARMS[:2]:
                pairs.append({"seed": seed, "reference": ref, "groups": {
                    k: pair_counts(raw[ARM], raw[ref], mask) for k, mask in all_scopes.items()}})
            if writer:
                writer.writerows((seed, *[key[f] for f in DATA_FIELDS], angle[i] if np.isfinite(angle[i]) else None,
                                  *(raw[a][field][i] for a in ARMS for field in (*ERRORS, "miss"))) for i, key in enumerate(keys))
    summary = {arm: dispersion(records[arm]) for arm in ARMS}
    result = {"status": "verified", "domain": "TFD model_val", "unique_targets": len(keys), "target_seed_pairs": len(keys)*3,
              "seeds": list(SEEDS), "decision": decision(summary[ARM]["overall"], summary[BASE]["overall"]),
              "metrics": list(METRICS), "turn_groups": "锚点速度≥1m/s、真实五秒弦长≥5m，30°分界；其余单列",
              "runs": records, "summary": summary, "paired_miss_transitions": pairs,
              "paired_differences": {a: paired_scores(summary[ARM], summary[a]) for a in ARMS[:2]},
              "training": training, "score_sources": sources, "source_code_sha256": {
                  str(p.relative_to(REPO)): sha256(p) for p in (Path(__file__).resolve(),
                  REPO/"scripts/audit_n21_endpoint_misses.py", REPO/"src/occluactisafe/evaluation/prediction_matrix_scores.py",
                  REPO/"src/occluactisafe/evaluation/hivt_result_audit.py")}}
    if out:
        publish(out/REPORT, result)
        plot(out, summary)
        publish(out/"终点监督评分产物与哈希.json", {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    parser.add_argument("--trial-run", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    root = args.dataset_root.resolve()
    trial = args.trial_run
    if trial is None:
        completed = [p for p in (root/NODE/"02_运行产物").glob("n21*endpoint_supervision*")
                     if (p/"evidence_index.json").is_file() and (p/"status.json").is_file()
                     and read(p/"status.json").get("status") == "completed"]
        require(len(completed) == 1, "找不到唯一已完成的终点监督运行，请用 --trial-run 指定")
        trial = completed[0]
    out = None
    if args.write:
        out = root/NODE/"03_验收证据"/("n21_endpoint_trial_" + uuid4().hex)
        out.mkdir(parents=True, exist_ok=False)
        print(out, flush=True)
    try:
        result = score(root, trial.resolve(), out)
    except BaseException as exc:
        if out:
            publish(out/"评分失败.json", {"status": "failed", "error": repr(exc)})
        raise
    print(json.dumps({a: {metric: result["summary"][a]["overall"][metric]["mean"] for metric in METRICS}
                      for a in ARMS}, ensure_ascii=False, indent=2))
    print(json.dumps(result["decision"], ensure_ascii=False))


if __name__ == "__main__":
    main()
