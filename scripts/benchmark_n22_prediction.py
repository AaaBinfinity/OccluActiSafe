"""用矩阵中的实际权重测量 batch=1 的预测接口耗时，IDE 默认读取唯一已完成的 TFD 矩阵。"""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occluactisafe.common.device import inventory, seed_everything, select_device
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.prediction_ablation import ARMS, make_variant
from occluactisafe.prediction.baselines import cv
from occluactisafe.prediction.baselines.gru import MultiModalGRU
from occluactisafe.prediction.baselines.hivt_adapter import HiVTAdapter
from occluactisafe.prediction.dataset import MaskedScaler, PredictionDataset
from occluactisafe.prediction.evaluate import sha256, write_json
from occluactisafe.prediction.hivt_train import MODEL_KEYS
from occluactisafe.prediction.rc_data import RCData
from occluactisafe.prediction.rc_train import MODEL_FIELDS, device_inputs, read_config
from occluactisafe.prediction.train import INPUTS

WARMUP, REPETITIONS = 20, 200
NODE = Path("artifacts/节点资料/N22_预测模型统一比较")


def prepare_inputs(root):
    cfg = read_config()
    bank = RCData(root / cfg["cache"], "model_val")
    if bank.cache_sha256 != cfg["cache_sha256"]:
        raise ValueError("N21 缓存身份不同")
    key = bank.keys[0]
    n04 = root / "artifacts/节点资料/N04_窗口预处理/01_最终结果/last_n04_fd47055e0f80407a87a0e05199e53a8a"
    dataset = PredictionDataset(n04, "model_val", normalized=False)
    ids = [i for i, r in enumerate(dataset.index) if (r["source_file"], r["group_id"]) == (key["source_file"], key["group_id"])]
    if len(ids) != 1:
        raise ValueError("N04 原始场景映射不唯一")
    sample = dataset.inputs(ids[0])
    i = sample["track_ids"].index(key["track_id"])
    scaler_file = n04 / "scaler.json"
    norm = MaskedScaler.transform(sample, json.loads(scaler_file.read_bytes()))
    gru = {k: np.ascontiguousarray(sample[k][i:i+1]) for k in ("feature_mask", "observed_mask", "actual_dt", "categories")}
    gru.update(features=np.ascontiguousarray(norm[i:i+1]), history_times=sample["history_times"][None],
               anchor_position=sample["features"][i:i+1, -1, :2])
    graph = bank.base.inputs([0])
    rc = bank.inputs([0])
    history = np.ascontiguousarray(sample["features"][i:i+1, :, :2])
    if not np.allclose(gru["anchor_position"], graph["target_origin"], rtol=0, atol=1e-8):
        raise ValueError("TFD 首个目标的 N04/N20 原点不同")
    cv_mask = gru["observed_mask"] & gru["feature_mask"][..., :2].all(axis=-1)
    raw = {"cv": (history, sample["history_times"], cv_mask, .1*np.arange(1, 51)),
           "gru": gru, "hivt": graph, "rc": rc, "model_val": bank,
           "n07_cache": root / "artifacts/节点资料/N07_GRU训练/01_最终结果/last_n07_fcb1259dedf24738a9265586e9f4df38/model_val_cache.npz"}
    identity = dict(target=key, raw_history_hash=sample["input_hash"], scaler_sha256=sha256(scaler_file),
                    cache_sha256=bank.cache_sha256, observed_actors=int(rc["agent_mask"].sum()),
                    lanes=int(graph["lane_mask"].sum()), history_steps=50, future_steps=50,
                    relative_step_seconds=.1, padded_actors=int(rc["agent_mask"].shape[1]))
    return raw, identity


def gru_inputs(data, device):
    dtypes = {"anchor_position": torch.float64, "feature_mask": torch.bool, "observed_mask": torch.bool,
              "categories": torch.long}
    return {k: torch.as_tensor(data[k], device=device, dtype=dtypes.get(k, torch.float32)) for k in INPUTS}


def rc_invoker(model, history, device):
    """RC 系列的共同计时边界，包含输入传输和输出还原到 N04 米制坐标。"""
    def invoke():
        out = model(device_inputs(history, device))
        xy = out["pred"][:, 0].cpu().numpy().astype(np.float64) + history["target_origin"][:, None, None]
        return xy, out["weights"][:, 0].cpu().numpy(), out["prediction_valid"][:, 0].cpu().numpy()
    return invoke


def model_call(arm, seed_dir, raw, device, expected_weight):
    if arm == "cv":
        history, times, mask, future = raw["cv"]
        def invoke():
            out = cv.predict(history, times, mask, future_times=future)
            return out["positions"], np.ones((1, 1)), out["valid"]
        return None, invoke, "cpu"
    best = seed_dir / "best.pt"
    if sha256(best) != expected_weight:
        raise ValueError(f"性能实测与评分权重 SHA 不同：{best}")
    payload = torch.load(best, map_location="cpu", weights_only=True)
    contract = payload["contract"]
    if arm == "gru":
        model = MultiModalGRU(future_steps=50, **contract["model"])
        def invoke():
            out = model(**gru_inputs(raw["gru"], device))
            return tuple(out[k].cpu().numpy() for k in ("pred", "weights", "prediction_valid"))
    elif arm == "hivt":
        model = HiVTAdapter(**{k: contract["recipe"][k] for k in MODEL_KEYS})
        def invoke():
            out = model(raw["hivt"])
            xy = out.xy.cpu().numpy().astype(np.float64) + raw["hivt"]["target_origin"][:, None, None]
            return xy, out.weights.cpu().numpy(), out.valid.cpu().numpy()
    else:
        model = make_variant(arm, **{k: contract["recipe"][k] for k in MODEL_FIELDS})
        invoke = rc_invoker(model, raw["rc"], device)
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, invoke, str(device)


@torch.inference_mode()
def replay_formal_batch(arm, model, raw, device, expected_xy, expected_weights):
    """独立重放原验证的前64条，核对首目标；不计入单条判定、时延和显存。"""
    bank = raw["model_val"]
    if arm == "gru":
        path = raw["n07_cache"]
        if sha256(path) != "abfd44b1f229c640c21bfb91040035bb2bab94619d93f283d67c871918a69c77":
            raise ValueError("原 GRU 验证输入身份改变")
        with np.load(path) as source:
            history = {k: source[k][:64] for k in INPUTS}
        out = model(**gru_inputs(history, device))
        xy = out["pred"][0].cpu().numpy()
        weights = out["weights"][0].cpu().numpy()
    elif arm == "hivt":
        history = bank.base.inputs(slice(0, 64))
        out = model(history)
        xy = out.xy[0].cpu().numpy().astype(np.float64) + history["target_origin"][0]
        weights = out.weights[0].cpu().numpy()
    else:
        history = bank.inputs(slice(0, 64))
        out = model(device_inputs(history, device))
        xy = out["pred"][0, 0].cpu().numpy().astype(np.float64) + history["target_origin"][0]
        weights = out["weights"][0, 0].cpu().numpy()
    return {"batch": 64, "max_difference_m": float(np.abs(xy-expected_xy).max()),
            "max_probability_difference": float(np.abs(weights-expected_weights).max()),
            "top_mode_equal": int(weights.argmax()) == int(expected_weights.argmax())}


def timed(invoke, cuda, samples=REPETITIONS, warmup=WARMUP):
    for _ in range(warmup):
        expected = invoke()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(samples):
        start = perf_counter_ns()
        out = invoke()
        if cuda:
            torch.cuda.synchronize()
        timings.append((perf_counter_ns()-start)/1e6)
        if any(not np.array_equal(before, after) for before, after in zip(expected, out, strict=True)):
            raise ValueError("同输入同权重的预测重复执行不一致")
    return timings, expected


def expected_prediction(arm, folder, source_hashes, key):
    if arm != "cv":
        path = folder / "validation_predictions.npz"
        if sha256(path) != source_hashes[path.name]:
            raise ValueError("原评分预测哈希有变")
        with np.load(path) as archive:
            logits = archive["logits"][0].astype(np.float64)
            exp_scores = np.exp(logits - logits.max())
            return archive["predictions"][0], exp_scores / exp_scores.sum()
    path = folder / "predictions.csv"
    if sha256(path) != source_hashes[path.name]:
        raise ValueError("原 CV 预测哈希有变")
    points = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source_file"] == key["source_file"] and row["track_id"] == str(key["track_id"]):
                t = round(float(row["relative_time_s"]) * 10)
                if t in points or row["mode"] != "0" or row["prediction_valid"] != "True":
                    raise ValueError("原 CV 目标预测网格重复或无效")
                points[t] = (float(row["local_x_m"]), float(row["local_y_m"]))
    if set(points) != set(range(1, 51)):
        raise ValueError("原 CV 目标缺少五秒内的预测")
    return np.array([[points[t] for t in range(1, 51)]]), np.ones(1)


def benchmark_case(arm, seed, seed_dir, hashes, raw, key, device, *, model_loader=None, replay_always=False):
    gc.collect()
    torch.cuda.empty_cache()
    reference, expected_weights = expected_prediction(arm, seed_dir, hashes, key)
    weight_sha = hashes.get("best.pt")
    loader = model_call if model_loader is None else model_loader
    model, invoke, label = loader(arm, seed_dir, raw, device, weight_sha)
    gpu = model is not None
    with torch.inference_mode():
        ms, (xy, weights, valid) = timed(invoke, gpu)
    peak = torch.cuda.max_memory_allocated() if gpu else 0
    params = sum(p.numel() for p in model.parameters()) if gpu else 0
    modes = 6 if gpu else 1
    if (xy.shape != (1, modes, 50, 2) or not np.isfinite(xy).all() or valid.shape != (1,) or not valid.all()
            or weights.shape != (1, modes) or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.allclose(weights.sum(-1), 1, rtol=0, atol=1e-6)):
        raise ValueError("输出形状、有限性或概率异常")
    delta = float(np.max(np.abs(reference - xy[0])))
    weight_delta = float(np.max(np.abs(expected_weights - weights[0])))
    same_top_mode = int(expected_weights.argmax()) == int(weights[0].argmax())
    valid_replay = delta <= 1e-4 and weight_delta <= 1e-5 and same_top_mode
    original_batch = None
    if gpu and (replay_always or not valid_replay):
        original_batch = replay_formal_batch(arm, model, raw, device, reference, expected_weights)
    return {"arm": arm, "seed": seed, "device": label, "K": modes, "parameters": params,
            "status": "verified" if valid_replay else "prediction_mismatch", "original_batch_replay": original_batch,
            "cuda_peak_allocated_bytes": peak, "p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "max_ms": max(ms), "max_difference_from_saved_m": delta, "max_mode_probability_difference": weight_delta,
            "top_mode_equal": same_top_mode, "best_sha256": weight_sha}, ms


def figures(dest, rows, raw_csv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    names = list(dict.fromkeys(r["arm"] for r in rows))
    for r in rows:
        shift = {None: 0, 17: -.15, 29: 0, 43: .15}[r["seed"]]
        y = names.index(r["arm"]) + shift
        ax.plot([r["p50_ms"], r["p95_ms"]], [y, y], color="#297b82")
        ax.plot(r["p50_ms"], y, marker="o", color="#297b82", markersize=4)
        ax.plot(r["p95_ms"], y, marker="|", color="#944211")
    ax.set(yticks=range(len(names)), yticklabels=names, xscale="log", xlabel="同步接口耗时（毫秒，对数刻度）",
           title="TFD 同一场景单目标预测耗时｜圆点为中位数，竖线为第95百分位")
    ax.grid(axis="x", alpha=.25)
    outputs = []
    for ext in ("png", "svg"):
        file = dest / f"预测矩阵单目标延迟与长尾.{ext}"
        fig.savefig(file, dpi=160)
        outputs.append({"file": file.name, "sha256": sha256(file), "source": raw_csv.name, "source_sha256": sha256(raw_csv)})
    plt.close(fig)
    write_json(dest / "预测性能图表来源与哈希.json", {"outputs": outputs})


def run(root, matrix):
    receipt = matrix / "TFD验证矩阵.json"
    report = json.loads(receipt.read_bytes())
    if report["status"] != "completed":
        raise ValueError("须使用已完成的 TFD 矩阵")
    dest = root / NODE / "03_验收证据" / f"n22_tfd_latency_{uuid4().hex}"
    dest.mkdir(parents=True, exist_ok=False)
    try:
        raw, input_info = prepare_inputs(root)
        arm_list = ("cv", "gru", "hivt", "full", *ARMS)
        cases = {}
        for row in report["runs"]:
            key = (row["arm"], None if row["arm"] == "cv" else int(row["seed"]))
            if key in cases:
                raise ValueError(f"矩阵重复项 {key}")
            cases[key] = row
        expected = [(arm, s) for arm in arm_list for s in ((None,) if arm == "cv" else (17, 29, 43))]
        if set(cases) != set(expected):
            raise ValueError("已完成矩阵的模型/种子清单不完整")
        device = select_device("cuda:0", torch)
        seed_everything(17, torch)
        results = []
        raw_csv = dest / "逐次同步预测耗时.csv"
        with execution_lock(root / "artifacts/节点资料/N17_检测器比较/.gpu_0.lock"), raw_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("模型", "种子", "计时序号", "耗时_ms"))
            for arm, seed in expected:
                row = cases[arm, seed]
                folder = (matrix / row["directory"]).resolve()
                if not folder.is_relative_to((root / "artifacts").resolve()):
                    raise ValueError("模型验证产物须属于项目硬盘")
                try:
                    summary, ms = benchmark_case(arm, seed, folder, row["source_sha256"], raw, input_info["target"], device)
                    writer.writerows((arm, seed, i, value) for i, value in enumerate(ms, 1))
                except (KeyError, ValueError, RuntimeError, OSError) as error:
                    summary = {"arm": arm, "seed": seed, "status": "failed", "error": repr(error)}
                f.flush()
                results.append(summary)
                write_json(dest / "逐配置进度.json", {"completed_cases": len(results), "results": results})
        verified = [row for row in results if row["status"] == "verified"]
        if verified:
            figures(dest, verified, raw_csv)
        write_json(dest / "预测接口时延核验.json", dict(status="verified" if len(verified) == len(expected) else "failed",
                   passed=len(verified), failed=len(expected)-len(verified), matrix_sha256=sha256(receipt), environment=inventory(torch, device),
                   input=input_info, batch=1, warmup=WARMUP, measured_per_config=REPETITIONS, boundary="主机内存已准备的合法输入至主机目标米制轨迹、概率和有效位；含传输与适配器图打包",
                   exclusions="输入缓存准备、数据读取、检测、通信、风险决策与执行",
                   memory="本进程PyTorch实际分配CUDA峰值，含已加载权重。未计驱动、保留池和其他进程。CV使用CPU。",
                   equivalence="一个目标实测与原验证批量导出的最大坐标差≤0.0001米，最大概率差≤0.00001，最高概率模式一致",
                   timings_sha256=sha256(raw_csv), rows=results))
    except Exception as error:
        write_json(dest / "运行失败.json", {"status":"failed","error":repr(error)})
        raise
    print(dest)
    if len(verified) != len(expected):
        raise RuntimeError(f"性能与预测一致性检查通过 {len(verified)}/{len(expected)}，逐项原值已保留")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-run", type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", read_config()["dataset_root"])).resolve()
    if args.matrix_run is None:
        manifests = list((root / NODE / "02_运行产物").glob("n22_tfd_matrix_*/TFD验证矩阵.json"))
        if len(manifests) != 1:
            raise ValueError(f"发现 {len(manifests)} 份矩阵清单，可用 --matrix-run 指定已完成的目录")
        args.matrix_run = manifests[0].parent
    run(root, args.matrix_run.resolve())
