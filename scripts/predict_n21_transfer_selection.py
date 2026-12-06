"""N21 双模型离线推理。IDE 默认检查，predict 打印指定验证历史的预测，measure 运行三种子回放。"""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts.audit_n21_decoder_comparison import relocated
from scripts.benchmark_n21_decoder_comparison import N22_TIME, N22_TIME_SHA, NODE
from scripts.benchmark_n22_prediction import REPETITIONS, WARMUP, figures, prepare_inputs, timed
from occluactisafe.common.device import inventory, seed_everything, select_device
from occluactisafe.evaluation.hivt_result_audit import SEEDS, identity, read, require
from occluactisafe.evaluation.prediction_matrix_scores import verified
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.evaluate import sha256
from occluactisafe.prediction.rc_data import RCData
from occluactisafe.prediction.rc_selection_inference import CANDIDATE_ARM, GUIDE_ARM, RCSelectionInference

SELECTION = NODE / "03_验收证据/n21_transfer_selection_271baae6879c49c185b0fc15035df871"
TARGETS = Path("artifacts/节点资料/N07_GRU训练/01_最终结果/last_n07_fcb1259dedf24738a9265586e9f4df38/model_val_targets.json")
SEAL = "三种子选择封存与输入哈希.json"
SEAL_SHA = "285a00a94bb8cce575a10fded0f6dc5ec1d6f8b2a89f21e4f23011683987f916"
REPORT = "双模型离线推理与回放核验.json"
INDEX = "双模型推理产物与哈希.json"


def resolve_files(root, entry, *, replay=True):
    files = {}
    names = {"best.pt", "manifest.json"}
    if replay:
        names |= {"validation_predictions.npz", "evidence_index.json"}
    for arm in (CANDIDATE_ARM, GUIDE_ARM):
        files[arm] = {}
        for original, digest in entry["sources"][arm].items():
            path = relocated(root, original)
            if path.name in names:
                files[arm][path.name] = verified(path, digest)
        require(set(files[arm]) == names, f"{arm} 冻结输入身份缺失")
    frozen = verified(root / SELECTION / entry["file"], entry["sha256"]) if replay else None
    return files, frozen


def restore(files, seed, device):
    end, vel = files[CANDIDATE_ARM], files[GUIDE_ARM]
    return RCSelectionInference.from_checkpoints(end["best.pt"], read(end["manifest.json"]),
                                                vel["best.pt"], read(vel["manifest.json"]),
                                                seed=seed, device=device)


def replay_metrics(actual, expected_xy, probabilities, expected_indices, selected_xy):
    """独立将冻结选择与前向回放对应；两侧使用原 N22 米制/概率容差。"""
    require(actual.candidate_xy_m.shape == expected_xy.shape and
            actual.candidate_probabilities.shape == probabilities.shape and
            actual.selected_index.shape == expected_indices.shape and actual.selected_xy_m.shape == selected_xy.shape,
            "实际回放的批量、目标数或时间网格不同")
    valid = int(actual.prediction_valid.sum())
    matched = int((actual.selected_index == expected_indices).sum())
    delta = float(np.abs(actual.candidate_xy_m - expected_xy).max())
    pd = float(np.abs(actual.candidate_probabilities - probabilities).max())
    sd = float(np.abs(actual.selected_xy_m - selected_xy).max())
    same_top = int((actual.candidate_probabilities.argmax(-1) == probabilities.argmax(-1)).sum())
    total = len(expected_indices)
    passed = valid == matched == same_top == total and delta <= 1e-4 and sd <= 1e-4 and pd <= 1e-5
    return dict(status="verified" if passed else "prediction_mismatch", targets=total, valid=valid,
                selected_index_matches=matched, original_top1_matches=same_top, candidate_max_difference_m=delta,
                selected_max_difference_m=sd, max_probability_difference=pd)


def measure_case(root, dest, entry, bank, history, writer, device):
    seed = entry["seed"]
    files, frozen = resolve_files(root, entry)
    with np.load(frozen, allow_pickle=False) as archive:
        expected_ids = archive["chosen"][:64]
        chosen_xy = archive["selected_xy_m"][:64]
    with np.load(files[CANDIDATE_ARM]["validation_predictions.npz"], allow_pickle=False) as archive:
        expected_xy = archive["predictions"][:64]
        logits = archive["logits"][:64].astype(np.float64)
    require(np.array_equal(chosen_xy, expected_xy[np.arange(64), expected_ids]), "原封存选择和原六轨坐标不一致")
    exp = np.exp(logits - logits.max(-1, keepdims=True))
    probabilities = exp / exp.sum(-1, keepdims=True)

    gc.collect()
    torch.cuda.empty_cache()
    model = restore(files, seed, device)
    ms, single = timed(lambda: model.predict(history), True)
    peak = torch.cuda.max_memory_allocated()
    writer.writerows((seed, i, val) for i, val in enumerate(ms, 1))
    first = replay_metrics(single, expected_xy[:1], probabilities[:1], expected_ids[:1], chosen_xy[:1])
    full = model.predict(bank.inputs(slice(0, 64)))
    batch_check = replay_metrics(full, expected_xy, probabilities, expected_ids, chosen_xy)
    first_of_batch = replay_metrics(type(full)(*(v[:1] for v in full)), expected_xy[:1], probabilities[:1],
                                    expected_ids[:1], chosen_xy[:1])
    actual_file = dest / f"种子{seed}单条与首批六模态回放.npz"
    np.savez_compressed(actual_file, **{f"{name}_{key}": value for name, result in (("batch1", single), ("batch64", full))
                                        for key, value in result._asdict().items()})
    return dict(seed=seed, arm="双模型离线首选", status="verified" if
                first["status"] == batch_check["status"] == "verified" else "prediction_mismatch",
                batch1_replay=first, original_batch_replay={"batch": 64, "first_target":first_of_batch, **batch_check},
                checkpoints={arm:sha256(paths["best.pt"]) for arm, paths in files.items()},
                evidence=entry, real_calls_per_network={"batch1":len(ms)+WARMUP,"batch64":1},
                original_candidate_probabilities_preserved=True, actual_file=actual_file.name,
                actual_sha256=sha256(actual_file), cuda_peak_allocated_bytes=peak,
                p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)), max_ms=max(ms))


def run(root, action="check", seed=17, index=0):
    seal = read(verified(root / SELECTION / SEAL, SEAL_SHA))
    require(seal["status"] == "frozen_before_future" and [e["seed"] for e in seal["sets"]] == list(SEEDS),
            "原选模封存或三种子次序有变")
    lock = root / "artifacts/节点资料/N17_检测器比较/.gpu_0.lock"
    if action == "predict":
        bank = RCData(relocated(root, seal["training_data"]["cache"]), "model_val")
        require(seal["training_data"]["cache_sha256"] == bank.cache_sha256, "历史缓存身份改变")
        if not 0 <= index < len(bank) or seed not in SEEDS:
            raise ValueError("模型种子不在已发布三组内或验证历史索引越界")
        entry = next(e for e in seal["sets"] if e["seed"] == seed)
        files, _ = resolve_files(root, entry, replay=False)
        with execution_lock(lock):
            seed_everything(17, torch)
            obj = restore(files, seed, select_device("cuda:0", torch)).predict(bank.inputs([index]))
        print(json.dumps({"seed":seed, "target":bank.keys[index], "coordinate_frame":"N04 local m",
                          **{k:v[0].tolist() for k,v in obj._asdict().items()}}, ensure_ascii=False))
        return
    if action not in ("check", "measure"):
        raise ValueError("未知的离线推理操作")
    old = read(verified(root / N22_TIME, N22_TIME_SHA))
    raw, info = prepare_inputs(root)
    bank = raw["model_val"]
    keys = read(verified(root / TARGETS, seal["keys_sha256"]))
    require(list(map(identity, keys)) == list(map(identity, bank.keys)), "历史和冻结选择的目标身份或顺序不同")
    require(info == old["input"] and seal["training_data"]["cache_sha256"] == bank.cache_sha256 and
            seal["targets_per_seed"] == len(bank) and old["batch"] == 1 and old["warmup"] == WARMUP and
            old["measured_per_config"] == REPETITIONS, "样本、预测缓存或计时协议不符")
    if action == "check":
        for entry in seal["sets"]:
            resolve_files(root, entry)
        print(f"已核验 3 对检查点、3 份选模封存和 {len(bank):,} 个验证目标身份。")
        return

    dest = root / NODE / "03_验收证据" / ("n21_transfer_inference_" + uuid4().hex)
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    rows = []
    try:
        timings = dest / "双网络与选轨逐次同步耗时.csv"
        with execution_lock(lock), timings.open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(("种子", "计时序号", "耗时_ms"))
            device = select_device("cuda:0", torch)
            env = inventory(torch, device)
            for key in ("torch", "cuda_build", "cudnn", "name", "capability"):
                require(env[key] == old["environment"][key], f"与原 N22 计时硬件软件项 {key} 不符")
            seed_everything(17, torch)
            for entry in seal["sets"]:
                row = measure_case(root, dest, entry, bank, raw["rc"], writer, device)
                rows.append(row)
                stream.flush()
                publish(dest / "逐种子进度.json", {"rows":rows})
                print(row["seed"], row["status"], row["p95_ms"], flush=True)
        figures(dest, rows, timings)
        paths = ["scripts/predict_n21_transfer_selection.py", "scripts/benchmark_n22_prediction.py",
                 "src/occluactisafe/prediction/rc_selection_inference.py", "src/occluactisafe/prediction/trajectory_selection.py",
                 "src/occluactisafe/prediction/rc_inference.py", "src/occluactisafe/prediction/rc_stgt.py",
                 "src/occluactisafe/prediction/rc_data.py", "src/occluactisafe/prediction/rc_train.py"]
        passed = sum(row["status"] == "verified" for row in rows)
        publish(dest / REPORT, dict(status="verified" if passed == len(SEEDS) else "failed", passed=passed,
                domain="TFD model_val", environment=env, input=info, original_batch_keys=bank.keys[:64], rows=rows,
                batch=1, warmup=WARMUP, measured_per_config=REPETITIONS, units="N04 local m, latency ms",
                boundary="同份主机历史到主机输出；含一次输入传输、两个完整 FP32 网络、还原 N04 坐标和选轨。",
                exclusions="不含读取文件、样本准备、权重加载、网络/消息传输、感知及控制。",
                memory=old["memory"], equivalence=old["equivalence"],
                reference_protocol={"path":str(root/N22_TIME),"sha256":N22_TIME_SHA},
                frozen_selection={"path":str(root/SELECTION/SEAL),"sha256":SEAL_SHA},
                raw_times_sha256=sha256(timings), source_sha256={p:sha256(REPO/p) for p in paths}))
        require(passed == len(SEEDS), f"{passed}/{len(SEEDS)} 种子回放通过")
    except BaseException as exc:
        publish(dest / "运行失败.json", {"error":repr(exc), "completed_cases":len(rows)})
        raise
    finally:
        publish(dest / INDEX, {p.name:sha256(p) for p in sorted(dest.iterdir()) if p.is_file()})
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--action", choices=("check", "predict", "measure"), default="check")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--index", type=int, default=0, help="TFD model_val 冻结目标索引，从零开始")
    args = parser.parse_args()
    run(args.dataset_root.resolve(), args.action, args.seed, args.index)
