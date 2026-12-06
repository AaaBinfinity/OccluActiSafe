"""比较目标行进轴与原终点监督。IDE 默认只读，--write 另存完整同目标评分。"""
import argparse
from contextlib import nullcontext
import csv
import json
import os
from pathlib import Path
import statistics
import sys
from uuid import uuid4

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts.audit_n21_decoder_comparison import DATA_FIELDS, relocated
from scripts.audit_n21_endpoint_misses import NODE, extra_runs
from scripts.score_n21_endpoint_trial import inspect_training, strata_for
from occluactisafe.evaluation.hivt_result_audit import ERRORS, SEEDS, compare_scalars, mode_metrics, read, require, table
from occluactisafe.evaluation.prediction_matrix_scores import reference, score_arrays, verified
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.evaluate import sha256

BASE = "endpoint_supervision"
ARM = "target_frame_residual"
REF = NODE / "03_验收证据/n21_endpoint_trial_cf43744f037e4fdaa9bb761ee8f3f571/终点监督三种子替换判定.json"
REF_SHA = "b5dfcc52ad648ffdb07c695af1c0abd83ff808240ce3e3d8749e0375889f3100"
BASE_INDEX = "b456a6dcb4912db4d9d11afc50c311f5b3e8882682689ba17a0c659740c18088"
METRICS = (*ERRORS, "oracle_miss_rate", "top1_miss_rate")
REPORT = "目标行进坐标残差三种子五条件比较.json"
RAW = "两种坐标残差逐目标五秒误差.csv"


def verify_recipe(new, old):
    base = old["contract"]["recipe"]
    require(base["comparison_arm"] == BASE and base["decoder"] == "velocity_residual"
            and base["endpoint_loss_weight"] == .25 and base["learning_rate"] == .0003
            and base["schedule_kind"] == "constant" and base["future_dt_s"] == .1, "对照必须是原冻结终点监督")
    expected = {**base, "comparison_arm": ARM, "decoder": ARM, "target_frame_min_speed_mps": 1.}
    require(new["contract"]["recipe"] == expected and all(new["config"].get(k) == v for k, v in expected.items()),
            "新配方偏离预登记的单一解码差异")
    require(all(old["contract"][k] == new["contract"][k] for k in ("budget", "data")), "训练数据或预算改变")


def summarize(values, mask):
    count = int(mask.sum())
    require(count > 0, "不能将空分母作为零误差")
    oracle = int(np.count_nonzero(values["miss"][mask]))
    top = int(np.count_nonzero(values["FDE_m"][mask] > 2.))
    return {"targets": count, "oracle_misses": oracle, "top1_misses": top,
            "oracle_miss_rate": oracle / count, "top1_miss_rate": top / count,
            **{k: float(values[k][mask].mean()) for k in ERRORS}}


def across_seeds(parts):
    require([r["seed"] for r in parts] == list(SEEDS), "分层种子不完整或排序错误")
    n = parts[0]["targets"]
    require(all(r["targets"] == n for r in parts), "种子没有相同分母")
    return {"targets_per_seed": n, "target_seed_pairs": len(parts)*n,
            "oracle_misses": sum(r["oracle_misses"] for r in parts), "top1_misses": sum(r["top1_misses"] for r in parts),
            "per_seed": parts, **{k: {"mean": statistics.mean(r[k] for r in parts),
                                       "sample_sd": statistics.stdev(r[k] for r in parts)} for k in METRICS}}


def decision(new, old):
    require(new["targets_per_seed"] == old["targets_per_seed"] == 11808
            and new["target_seed_pairs"] == old["target_seed_pairs"] == 35424, "五条件正式分母不符")
    checks = {"oracle_5s_miss_strictly_lower": new["oracle_misses"] < old["oracle_misses"],
              "minADE_not_higher": new["minADE_m"]["mean"] <= old["minADE_m"]["mean"],
              "minFDE_not_higher": new["minFDE_m"]["mean"] <= old["minFDE_m"]["mean"],
              "top1_FDE_not_higher": new["FDE_m"]["mean"] <= old["FDE_m"]["mean"],
              "top1_5s_miss_not_higher": new["top1_misses"] <= old["top1_misses"]}
    return {"checks": checks, "replace_endpoint_supervision_for_TFD_development": all(checks.values())}


def plots(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, name, title in zip(axes, ("oracle_miss_rate", "top1_miss_rate"), ("六条候选", "最高概率单条")):
        for arm, label in ((BASE, "原终点监督"), (ARM, "目标行进轴")):
            for j, seed in enumerate(SEEDS):
                rates = [summary[arm][f"{seconds}s"]["overall"]["per_seed"][j][name] * 100 for seconds in (1,2,3,5)]
                ax.plot((1,2,3,5), rates, "o-", ms=3, alpha=.8, color="#176c89" if arm == ARM else "#ab6039",
                        label=label if j == 0 else None)
        ax.set(title=title, xlabel="预测时域（秒）", ylabel="终点误差超过 2 米的目标（%）", xticks=[1,2,3,5])
        ax.grid(axis="y", alpha=.2)
        ax.legend()
    fig.suptitle("每条线为一个独立种子，TFD 模型验证每种子 11,808 个目标")
    outputs = []
    for ext in ("png", "svg"):
        p = out / ("两种残差坐标的分时域漏预测率." + ext)
        fig.savefig(p, dpi=160)
        outputs.append({"file": p.name, "sha256": sha256(p)})
    plt.close(fig)
    publish(out/"图表来源与哈希.json", {"sources": {n: sha256(out/n) for n in (REPORT, RAW)}, "outputs": outputs})


def score(root, trial, out=None):
    ref = read(verified(root / REF, REF_SHA))
    old_folder = relocated(root, ref["runs"][BASE][0]["directory"]).parent
    index = read(verified(old_folder/"evidence_index.json", BASE_INDEX))
    old_meta = read(verified(old_folder/"manifest.json", index["manifest.json"]))
    frozen_data = old_meta["contract"]["data"]
    base = extra_runs(old_folder, root, frozen_data)
    candidate = extra_runs(trial, root, frozen_data)
    meta = read(verified(trial/"manifest.json", candidate[0]["run_manifest_sha256"]))
    verify_recipe(meta, old_meta)
    n07 = relocated(root, ref["runs"]["gru"][0]["directory"]).parent
    keys, truth = reference(n07)
    masks, angle, sources = strata_for(root, frozen_data, keys, truth, n07)
    masks["overall"] = np.ones(len(keys), dtype=bool)
    sources.update({str(root/REF): REF_SHA, str(old_folder/"evidence_index.json"): BASE_INDEX,
                    str(trial/"evidence_index.json"): sha256(trial/"evidence_index.json")})
    summary = {a: {f"{h}s": {k: [] for k in masks} for h in (1,2,3,5)} for a in (BASE, ARM)}
    training = []
    with ((out/RAW).open("x", encoding="utf-8-sig", newline="") if out else nullcontext(None)) as f:
        writer = csv.writer(f) if f else None
        if writer:
            writer.writerow(("arm", "seed", *DATA_FIELDS, "chord_angle_deg", *ERRORS, "oracle_miss", "top1_miss"))
        for arm, runs in ((BASE, base), (ARM, candidate)):
            for seed, row in zip(SEEDS, runs, strict=True):
                require(seed == row["seed"], "种子原序不同")
                folder = relocated(root, row["directory"])
                for name, d in row["source_sha256"].items():
                    sources[str(verified(folder/name, d))] = d
                if arm == ARM:
                    training.append(inspect_training(folder, meta, keys, row))
                with np.load(folder/"validation_predictions.npz", allow_pickle=False) as data:
                    pred, logits = data["predictions"], data["logits"]
                native = score_arrays(keys, truth, pred, logits, table(folder/"per_agent_metrics.csv"))
                compare_scalars(native["overall"], row["metrics"]["overall"])
                require(native["categories"].keys() == row["metrics"]["categories"].keys(), "目标类别不同")
                for cat, metrics in native["categories"].items():
                    compare_scalars(metrics, row["metrics"]["categories"][cat])
                for h in (1,2,3,5):
                    values, _ = mode_metrics(pred[:, :, :h*10], logits, truth[:, :h*10])
                    for k, mask in masks.items():
                        summary[arm][f"{h}s"][k].append({"seed": seed, **summarize(values, mask)})
                if writer:
                    writer.writerows((arm, seed, *(key[k] for k in DATA_FIELDS), angle[i] if np.isfinite(angle[i]) else None,
                                      *(values[k][i] for k in ERRORS), values["miss"][i], values["FDE_m"][i] > 2.)
                                     for i,key in enumerate(keys))
    summary = {a: {h: {k: across_seeds(parts) for k, parts in strata.items()} for h,strata in detail.items()}
               for a,detail in summary.items()}
    result = {"status": "verified", "role": "TFD model_val", "summary": summary, "training": training,
              "decision": decision(summary[ARM]["5s"]["overall"], summary[BASE]["5s"]["overall"]),
              "horizons_s": [1,2,3,5], "miss_threshold_m_strictly_greater": 2., "score_sources": sources,
              "source_code_sha256": {str(p.relative_to(REPO)): sha256(p) for p in
                    (Path(__file__).resolve(), REPO/"scripts/score_n21_endpoint_trial.py", REPO/"scripts/audit_n21_endpoint_misses.py",
                     REPO/"src/occluactisafe/evaluation/hivt_result_audit.py", REPO/"src/occluactisafe/evaluation/prediction_matrix_scores.py")}}
    if out:
        publish(out/REPORT, result)
        plots(out, summary)
        publish(out/"目标坐标评分产物与哈希.json", {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset-root", type=Path, default=Path(os.getenv("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    cli.add_argument("--trial-run", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args(argv)
    root = args.dataset_root.resolve()
    runs = [args.trial_run] if args.trial_run else [p for p in (root/NODE/"02_运行产物").glob("n21*target_frame_residual*")
                                                    if (p/"evidence_index.json").is_file() and read(p/"status.json")["status"]=="completed"]
    require(len(runs) == 1, "需要唯一完整三种子目标行进坐标运行，可用 --trial-run 指定")
    out = None
    if args.write:
        out = root/NODE/"03_验收证据"/("n21_target_frame_trial_" + uuid4().hex)
        out.mkdir(parents=True, exist_ok=False)
        print(out, flush=True)
    try:
        result = score(root, runs[0].resolve(), out)
    except BaseException as e:
        if out:
            publish(out/"评分失败.json", {"status":"failed", "error":repr(e)})
        raise
    print(json.dumps(result["decision"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
