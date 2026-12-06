"""以 N22 的真实输入、计时边界和数值容差评估 N21 候选。IDE 默认只检查输入。"""
import argparse
import csv
import os
from pathlib import Path
import sys
from uuid import uuid4

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
from scripts.audit_n21_decoder_comparison import CANDIDATES, MATRIX, candidate_rows, relocated
from scripts.benchmark_n22_prediction import (REPETITIONS, WARMUP, benchmark_case, figures,
                                              prepare_inputs, rc_invoker)
from occluactisafe.common.device import inventory, seed_everything, select_device
from occluactisafe.evaluation.hivt_result_audit import SEEDS, read, require
from occluactisafe.evaluation.prediction_matrix_scores import verified
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.evaluate import sha256
from occluactisafe.prediction.rc_train import COMPARISON_DECODERS as DECODERS


NODE = Path("artifacts/节点资料/N21_可靠性时空图预测")
N22_TIME = Path("artifacts/节点资料/N22_预测模型统一比较/03_验收证据/n22_tfd_latency_af5c1b673c41460291e0ee14d6620647/预测接口时延核验.json")
N22_TIME_SHA = "f551c12acfcdc1c70eabb93859d0299090aebcc0c8c5611b9c16a177e91d2ee1"
N22_MANIFEST_SHA = "4d5f520a728895be26974d783858025a430a862fd12ef53c0c90493bff9a5a97"


def find_runs(root, explicit):
    """显式提供或按唯一已完成运行自动解析全部三臂；不按创建时间挑选结果。"""
    base = (root / NODE / "02_运行产物").resolve()
    if explicit:
        dirs = [p.resolve() for p in explicit]
    else:
        dirs = []
        for arm in CANDIDATES:
            matches = [p for p in base.glob(f"n21_rc_comparison_{arm}_train_*")
                       if (p / "evidence_index.json").is_file() and read(p / "status.json")["status"] == "completed"]
            require(len(matches) == 1, f"{arm} 完成运行有 {len(matches)} 份；请提供各臂明确目录")
            dirs.extend(matches)
    require(len(dirs) == len(CANDIDATES) and all(d.parent == base for d in dirs),
            "需要硬盘 N21 运行目录下的三个已完成候选")
    manifest = verified(root / MATRIX / "manifest.json", N22_MANIFEST_SHA)
    contract = read(manifest)["contract"]
    complete = {}
    for d in dirs:
        rows = candidate_rows(d, contract)
        arm = rows[0]["arm"]
        require(arm not in complete and [r["seed"] for r in rows] == list(SEEDS), "重复对照或缺少种子")
        complete[arm] = rows
    require(set(complete) == set(CANDIDATES), "候选矩阵不完整")
    return [row for arm in CANDIDATES for row in complete[arm]]


def candidate_loader(arm, seed_dir, raw, device, weight_sha):
    from occluactisafe.prediction.rc_inference import load_rc_for_inference
    checkpoint = verified(seed_dir / "best.pt", weight_sha)
    manifest = read(seed_dir.parent / "manifest.json")
    seed = int(seed_dir.name.removeprefix("seed_"))
    recipe = manifest["contract"]["recipe"]
    require(arm in DECODERS and recipe.get("comparison_arm") == arm and recipe.get("decoder") == DECODERS[arm]
            and recipe.get("schedule_kind") == "constant" and recipe.get("future_dt_s") == .1
            and recipe.get("learning_rate") == .0003, "候选权重的实验臂、解码器、时间步或学习率不同")
    # 加载器要求 best.pt 内的完整 contract 与 manifest.contract+seed 完全相等，
    # 由已核实的检查点契约恢复模型结构，避免从未记录的 CLI 默认值重建。
    model = load_rc_for_inference(checkpoint, manifest, seed=seed).to(device).eval()
    return model, rc_invoker(model, raw["rc"], device), str(device)


def case_status(row):
    replay = row["original_batch_replay"]
    require(replay is not None and replay["batch"] == 64, "缺少原始物理批量的独立回放")
    same = (0 <= replay["max_difference_m"] <= 1e-4 and
            0 <= replay["max_probability_difference"] <= 1e-5 and replay["top_mode_equal"])
    return {**row, "batch1_status": row["status"],
            "original_batch_status": "verified" if same else "prediction_mismatch",
            "status": "verified" if same and row["status"] == "verified" else "prediction_mismatch"}


def target_frame_runs(root, directory):
    from scripts.audit_n21_endpoint_misses import extra_runs
    from scripts.score_n21_target_frame import ARM, BASE, BASE_INDEX, REF, REF_SHA, verify_recipe

    previous = read(verified(root / REF, REF_SHA))["runs"][BASE]
    baseline = relocated(root, previous[0]["directory"]).parent
    index = read(verified(baseline / "evidence_index.json", BASE_INDEX))
    old = read(verified(baseline / "manifest.json", index["manifest.json"]))
    rows = extra_runs(directory, root, old["contract"]["data"])
    manifest = read(verified(directory / "manifest.json", rows[0]["run_manifest_sha256"]))
    verify_recipe(manifest, old)
    require([row["seed"] for row in rows] == list(SEEDS), "行进坐标对照缺少规定的三个种子")
    return [{**row, "arm": ARM} for row in rows]


def run(root, directories, measure=False, *, target_frame=None):
    require(target_frame is None or not directories, "新臂与原有三臂须分别计时")
    rows = find_runs(root, directories) if target_frame is None else target_frame_runs(root, target_frame)
    expected = 9 if target_frame is None else len(SEEDS)
    frozen = read(verified(root / N22_TIME, N22_TIME_SHA))
    raw, info = prepare_inputs(root)
    require(info == frozen["input"] and frozen["batch"] == 1 and frozen["warmup"] == WARMUP
            and frozen["measured_per_config"] == REPETITIONS, "基准目标、20预热/200实测协议或历史身份改变")
    if not measure:
        print(f"{expected} 份训练权重、原始预测、配置与样本顺序已核对；首个验证目标 {info['target']['track_id']}。")
        return None
    prefix = "n21_decoder_latency_" if target_frame is None else "n21_target_frame_latency_"
    dest = root / NODE / "03_验收证据" / (prefix + uuid4().hex)
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    timings = dest / "逐次同步预测耗时.csv"
    done = []
    try:
        with execution_lock(root / "artifacts/节点资料/N17_检测器比较/.gpu_0.lock"):
            device = select_device("cuda:0", torch)
            env = inventory(torch, device)
            for field in ("torch", "cuda_build", "cudnn", "name", "capability"):
                require(env[field] == frozen["environment"][field], f"与冻结时延环境 {field} 不同")
            seed_everything(17, torch)
            with timings.open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("模型", "种子", "计时序号", "耗时_ms"))
                for r in rows:
                    arm, seed = r["arm"], r["seed"]
                    folder = relocated(root, r["directory"])
                    provenance = dict(run=r["directory"], run_manifest_sha256=r["run_manifest_sha256"],
                                      run_index_sha256=r["run_index_sha256"],
                                      checkpoint_sha256=r["source_sha256"]["best.pt"],
                                      predictions_sha256=r["source_sha256"]["validation_predictions.npz"])
                    try:
                        summary, samples = benchmark_case(arm, seed, folder, r["source_sha256"], raw, info["target"],
                                                         device, model_loader=candidate_loader, replay_always=True)
                        require(len(samples) == REPETITIONS, "候选计时次数不同")
                        writer.writerows((arm, seed, i, value) for i, value in enumerate(samples, 1))
                        report = case_status(summary)
                    except (OSError, ValueError, RuntimeError, KeyError) as exc:
                        report = {"arm": arm, "seed": seed, "status": "failed", "error": repr(exc)}
                    done.append({**report, **provenance})
                    f.flush()
                    publish(dest / "逐配置进度.json", {"cases": done})
        passed = [row for row in done if row["status"] == "verified"]
        measured = [row for row in done if "p95_ms" in row]
        if measured:
            figures(dest, measured, timings)
        source_paths = (Path(__file__).resolve(), REPO / "scripts/benchmark_n22_prediction.py",
                        REPO / "scripts/audit_n21_decoder_comparison.py", REPO / "src/occluactisafe/prediction/rc_inference.py",
                        REPO / "src/occluactisafe/prediction/rc_stgt.py", REPO / "src/occluactisafe/prediction/rc_train.py")
        publish(dest / "候选解码器时延与重放核验.json", {
            "status": "verified" if len(passed) == expected else "failed", "passed": len(passed), "failed": expected-len(passed),
            "domain": "TFD model_val", "environment": env, "input": info, "batch": 1,
            "warmup": WARMUP, "measured_per_config": REPETITIONS, "rows": done,
            **{k: frozen[k] for k in ("boundary", "exclusions", "memory", "equivalence")},
            "original_batch": "独立重放原前64个验证样本，单独核对第1个目标；不计入单样本时延与峰值显存。",
            "prior_benchmark": {"path": str(root / N22_TIME), "sha256": N22_TIME_SHA},
            "raw_times_sha256": sha256(timings),
            "source_sha256": {p.relative_to(REPO).as_posix(): sha256(p) for p in source_paths}})
    except BaseException as exc:
        publish(dest / "运行失败.json", {"status": "failed", "error": repr(exc), "completed_cases": len(done)})
        raise
    finally:
        publish(dest / "计时产物与哈希.json", {f.name: sha256(f) for f in sorted(dest.iterdir()) if f.is_file()})
    require(len(passed) == expected, f"通过 {len(passed)}/{expected}，失败与逐次原值已保留在 {dest}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    parser.add_argument("--candidate-run", type=Path, action="append", default=[])
    parser.add_argument("--target-frame-run", type=Path, help="独立计时已完成的目标行进坐标三种子训练目录")
    parser.add_argument("--action", choices=("check", "measure"), default="check")
    args = parser.parse_args()
    run(args.dataset_root.resolve(), args.candidate_run, args.action == "measure", target_frame=args.target_frame_run)
