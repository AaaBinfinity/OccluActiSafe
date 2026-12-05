"""在与 N07 相同的 TFD 目标和预算上训练、恢复及统一评测官方 HiVT。"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml

from occluactisafe.common.config import PROJECT_ROOT, _UniqueLoader
from occluactisafe.common.device import inventory, seed_everything, select_device
from occluactisafe.common.device_smoke import load_smoke_config
from occluactisafe.common.run_manifest import _source_identity
from occluactisafe.evaluation.prediction_metrics import MetricAccumulator, score_target
from occluactisafe.experiments.detector_server import execution_lock
from .evaluate import sha256, write_json
from .hivt_plots import render
from .telemetry import StepLog
from .train import enforce_budget, load_checkpoint, save_checkpoint, working_set_bytes


CONFIG = PROJECT_ROOT / "configs/experiments/tfd_hivt.yaml"
BUDGET = PROJECT_ROOT / "configs/runtime/n06.yaml"
MODEL_KEYS = ("historical_steps", "future_steps", "num_modes", "embed_dim", "dropout")
SOURCE_COMMIT = "8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c"


def read_config(path=CONFIG):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.load(stream, Loader=_UniqueLoader)
    if cfg["seeds"] != [17, 29, 43] or cfg["epochs"] != 3 or cfg["batch_size"] != 64:
        raise ValueError("正式训练须使用 N07 的三种子、三轮、批量64")
    if tuple(cfg[name] for name in MODEL_KEYS[:3]) != (50, 50, 6):
        raise ValueError("正式 TFD 历史/未来/模态数须为50/50/6")
    return cfg


def resolved_root(cfg):
    path = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", cfg["dataset_root"])).expanduser()
    if not path.is_absolute():
        raise ValueError("dataset_root 须为绝对路径")
    return path.resolve()


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def check_bank(train, val, expected_sha256):
    if (len(train), len(val)) != (26413, 11808):
        raise ValueError("训练/验证目标数与 N07 冻结记录不符")
    if train.cache_sha256 != val.cache_sha256 or train.cache_sha256 != expected_sha256:
        raise ValueError("训练/验证输入与冻结缓存 SHA 不同")
    for name, digest in train.manifest["identity"]["assets"].items():
        path = (train.root / name).resolve()
        if not path.is_relative_to(train.root) or sha256(path) != digest:
            raise ValueError(f"N20 输入资产路径或哈希错误：{name}")
    return {"cache_sha256": train.cache_sha256, "train_targets": len(train), "validation_targets": len(val)}


def forward_targets(model, bank, indices, *, require_complete=True):
    batch = bank.inputs(indices)
    # N04 原点只在网外做坐标还原。forward 的历史、图与静态道路绝不接收未来。
    output = model(batch)
    if output.valid.shape != (len(indices),) or (require_complete and not torch.all(output.valid)) or not torch.isfinite(output.xy).all() or not torch.isfinite(output.logits).all():
        raise ValueError("完整监督目标出现无效预测或非有限输出")
    if output.logits.shape != (len(indices), model.num_modes) or output.xy.shape != (
            len(indices), model.num_modes, model.future_steps, 2):
        raise ValueError("HiVT 预测维度和模型声明不符")
    return output, np.asarray(batch["target_origin"], dtype=np.float64)


def update(model, optimizer, data, ids, cfg, device):
    optimizer.zero_grad(set_to_none=True)
    output, origin = forward_targets(model, data, ids, require_complete=False)
    truth, mask = data.labels(ids)
    relative = torch.as_tensor(truth - origin[:, None], dtype=output.xy.dtype, device=device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=device) & output.valid[:, None]
    if not bool(mask.any()):
        return None
    if not bool(mask.all()):
        raise ValueError("N07 的50点完整监督清单含缺测标签")
    terms = model.loss(output, relative, mask)
    loss = terms["loss"]
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("HiVT 训练损失非有限")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        errors = torch.linalg.vector_norm(output.xy - relative[:, None], dim=-1)
        minade = errors.mean(dim=-1).min(dim=-1).values.mean()
    return dict(loss=float(loss.detach()), regression_loss=float(terms["reg_loss"].detach()),
                classification_loss=float(terms["cls_loss"].detach()), train_minADE_m=float(minade),
                gradient_norm_before_clip=float(norm))


@torch.inference_mode()
def evaluate(model, data, batch_size, *, save_dir=None, guard=None):
    model.eval()
    overall, categories = MetricAccumulator(), {}
    predictions, logits, measurements = [], [], []
    replay_sample = None
    for offset in range(0, len(data), batch_size):
        if guard:
            guard()
        ids = np.arange(offset, min(offset + batch_size, len(data)))
        out, origins = forward_targets(model, data, ids)
        pred = out.xy.detach().cpu().numpy().astype(np.float64) + origins[:, None, None]
        mode_logits = out.logits.detach().cpu().numpy()
        if offset == 0:
            count = min(8, len(ids))
            replay_sample = {"first_target_keys": list(data.keys[:count]), "count": count,
                             "predictions_sha256": hashlib.sha256(pred[:count].tobytes()).hexdigest(),
                             "logits_sha256": hashlib.sha256(mode_logits[:count].tobytes()).hexdigest()}
        truth, mask = data.labels(ids)
        for i, index in enumerate(ids):
            key = data.keys[index]
            row = score_target(pred[i], truth[i], mask[i], top_k=pred.shape[1], logits=mode_logits[i])
            overall.add(row)
            categories.setdefault(str(key["category"]), MetricAccumulator()).add(row)
            if save_dir:
                measurements.append({**key, **row})
        if save_dir:
            predictions.append(pred)
            logits.append(mode_logits)
    if save_dir:
        np.savez_compressed(save_dir / "validation_predictions.npz", predictions=np.concatenate(predictions),
                            logits=np.concatenate(logits))
        write_table(save_dir / "per_agent_metrics.csv", measurements)
    return {"overall": overall.summary(), "categories": {key: value.summary() for key, value in categories.items()},
            "replay_sample": replay_sample}


def _initial_progress():
    return dict(epoch=0, next_batch=0, steps=0, elapsed_seconds=0., best_score=None, best_sha256=None,
                epoch_loss_sum=0., epoch_grad_max=0., curve=[], step_log_prefix_sha256=None)


def preserve_best(source, destination):
    """不可变副本优先用硬链接，随后 best.pt 的原子替换不影响旧检查点的恢复。"""
    if not destination.exists():
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)


def resumed_elapsed(checkpoint, progress):
    """冻结配方不允许从旧快照重放未入快照的曝光；保留全部中断证据。"""
    parent = Path(checkpoint).parent
    for name in ("failure.json", "result.json"):
        if (parent / name).is_file():
            record = json.loads((parent / name).read_bytes())
            if record.get("last_logged_step", progress["steps"]) > progress["steps"] or record.get("active_batch_size", 0):
                raise ValueError("中断尾部存在已记录或可能发生的额外曝光；须另行核算后再恢复")
            if record.get("status") == "completed":
                raise ValueError("该种子已完整训练并导出")
            return max(progress["elapsed_seconds"], record.get("wall_seconds", record.get("elapsed_seconds", 0.)))
    raise ValueError("缺少上次运行的受控暂停/失败回执，无法核实墙钟与重放曝光")


def train_seed(cfg, train, val, model_factory, directory, device, contract, *, resume=None, pause_after_step=None):
    directory.mkdir()
    seed = contract["seed"]
    seed_everything(seed, torch)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    progress = _initial_progress()
    if resume:
        progress = load_checkpoint(resume, model, optimizer, contract)
        progress["elapsed_seconds"] = resumed_elapsed(resume, progress)
        if progress["best_sha256"]:
            name = f"best_{progress['best_sha256']}.pt"
            old_best = Path(resume).parent / name
            if sha256(old_best) != progress["best_sha256"]:
                raise ValueError("旧 best 与检查点指纹不符")
            preserve_best(old_best, directory / name)
            preserve_best(old_best, directory / "best.pt")
        if progress["curve"]:
            write_table(directory / "epoch_metrics.csv", progress["curve"])
    batch_size = cfg["batch_size"]
    prior = progress["elapsed_seconds"]
    budget = contract["budget"]

    def elapsed():
        return prior + time.perf_counter() - started

    def guard():
        enforce_budget(budget, started, prior, directory)
        if device.type == "cuda" and torch.cuda.max_memory_reserved(device) > budget["max_gpu_allocator_mib"] * 1024**2:
            raise RuntimeError("GPU 峰值超过冻结预算")

    def snapshot(filename):
        progress["elapsed_seconds"] = elapsed()
        save_checkpoint(directory / filename, model, optimizer, contract, progress)

    log = StepLog(directory / "step_metrics.csv", source=Path(resume).parent / "step_metrics.csv" if resume else None,
                  steps=progress["steps"], prefix_sha256=progress["step_log_prefix_sha256"])
    active_batch_size = 0
    publishing_epoch = False
    try:
        snapshot("latest.pt")
        for epoch in range(progress["epoch"], cfg["epochs"]):
            model.train()
            order = np.random.default_rng(seed + epoch).permutation(len(train))
            for bi in range(progress["next_batch"], math.ceil(len(order) / batch_size)):
                guard()
                if progress["steps"] >= budget["max_optimizer_steps"]:
                    raise RuntimeError("达到 N06 优化步数上限")
                ids = order[bi * batch_size:(bi + 1) * batch_size]
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tick = time.perf_counter()
                active_batch_size = len(ids)
                values = update(model, optimizer, train, ids, cfg, device)
                if values is None:
                    active_batch_size = 0
                    write_json(directory / "无监督批次.json", {"epoch": epoch + 1, "batch_index": bi + 1,
                               "target_indices": ids.tolist(), "valid_future_steps": 0, "optimizer_updates": 0,
                               "updates_before_batch": progress["steps"]})
                    raise ValueError("无监督批次已跳过优化；实际样本与冻结的完整监督分母不符")
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step = progress["steps"] + 1
                log.append({**values, "global_step": step, "epoch": epoch + 1, "batch_index": bi + 1,
                            "target_count": len(ids), "learning_rate": optimizer.param_groups[0]["lr"],
                            "step_seconds": time.perf_counter() - tick, "elapsed_seconds": elapsed(),
                            "gpu_reserved_mib": torch.cuda.memory_reserved(device) / 1024**2 if device.type == "cuda" else None,
                            "gpu_allocated_mib": torch.cuda.memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
                            "host_working_set_mib": working_set_bytes() / 1024**2,
                            "batch_target_indices": json.dumps(ids.tolist(), separators=(",", ":"))})
                progress.update(steps=step, next_batch=bi + 1, step_log_prefix_sha256=log.sha256,
                                epoch_loss_sum=progress["epoch_loss_sum"] + values["loss"],
                                epoch_grad_max=max(progress["epoch_grad_max"], values["gradient_norm_before_clip"]))
                active_batch_size = 0
                if step % 200 == 0 or step == pause_after_step:
                    snapshot("latest.pt")
                    print(f"N20 seed={seed} epoch={epoch + 1} step={step} loss={values['loss']:.5f}", flush=True)
                if step == pause_after_step:
                    render(directory)
                    result = {"status": "paused", "seed": seed, "steps": step, "wall_seconds": elapsed(),
                              "latest_sha256": sha256(directory / "latest.pt")}
                    write_json(directory / "result.json", result)
                    return result
            validation = evaluate(model, val, batch_size, guard=guard)
            metrics = validation["overall"]
            score = metrics["minADE_m"]
            if score is None or metrics["scored"] != len(val):
                raise RuntimeError("完整验证缺少可计分目标")
            improved = progress["best_score"] is None or score < progress["best_score"]
            publishing_epoch = True
            progress["curve"].append({"epoch": epoch + 1, "steps": progress["steps"],
                                      "train_loss": progress["epoch_loss_sum"] / progress["next_batch"],
                                      "gradient_norm_max": progress["epoch_grad_max"], **metrics})
            progress.update(epoch=epoch + 1, next_batch=0, epoch_loss_sum=0., epoch_grad_max=0.)
            if improved:
                progress["best_score"] = score
                progress["best_replay_sample"] = validation["replay_sample"]
                snapshot("best.pt")
                progress["best_sha256"] = sha256(directory / "best.pt")
                preserve_best(directory / "best.pt", directory / f"best_{progress['best_sha256']}.pt")
            snapshot("latest.pt")
            publishing_epoch = False
            write_table(directory / "epoch_metrics.csv", progress["curve"])
            print(f"N20 seed={seed} epoch={epoch + 1} model_val minADE={score:.5f} m", flush=True)
        guard()
        if sha256(directory / "best.pt") != progress["best_sha256"]:
            raise ValueError("best 与最后检查点引用不一致")
        # 此后的模型装载的是最佳轮，训练续点必须继续指向最后一次优化更新。
        publishing_epoch = True
        load_checkpoint(directory / "best.pt", model, None, contract)
        final = evaluate(model, val, batch_size, save_dir=directory, guard=guard)
        if final["replay_sample"] != progress["best_replay_sample"]:
            raise ValueError("重载前后同一验证目标的完整6模态轨迹或logits出现字节差异")
        if abs(final["overall"]["minADE_m"] - progress["best_score"]) > 1e-9:
            raise ValueError("重载的 best 预测与模型选择时的全验证分数不一致")
        render(directory)
        guard()
        result = {"status": "completed", "seed": seed, "steps": progress["steps"], "epochs": progress["epoch"],
                  "metrics": final, "wall_seconds": elapsed(), "step_log_prefix_sha256": log.sha256,
                  "best_sha256": progress["best_sha256"], "latest_sha256": sha256(directory / "latest.pt"),
                  "checkpoint_reload_equal": True,
                  "predictions_sha256": sha256(directory / "validation_predictions.npz"),
                  "per_agent_sha256": sha256(directory / "per_agent_metrics.csv"),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
        write_json(directory / "result.json", result)
        return result
    except BaseException as exc:
        # 批次边界上可以安全封存；模型若正更新则继续保留此前完整发布的 latest。
        checkpoint_error = None
        if not publishing_epoch and not active_batch_size and log.rows == progress["steps"]:
            try:
                snapshot("latest.pt")
            except Exception as save_error:
                checkpoint_error = repr(save_error)
        write_json(directory / "failure.json", {"error": repr(exc), "last_logged_step": log.rows,
                                                "active_batch_size": active_batch_size, "elapsed_seconds": elapsed(),
                                                "source_checkpoint": "latest.pt", "checkpoint_error": checkpoint_error})
        try:
            render(directory)
        except Exception as plot_error:
            write_json(directory / "plot_failure.json", {"error": repr(plot_error)})
        raise
    finally:
        log.close()


def training_identity():
    from . import hivt_data
    from .baselines import hivt_adapter
    from . import hivt_plots, train, telemetry
    from occluactisafe.evaluation import prediction_metrics
    from occluactisafe.common import device, device_smoke

    paths = [Path(__file__), CONFIG, BUDGET]
    for module in (hivt_data, hivt_adapter, hivt_plots, train, telemetry, prediction_metrics, device, device_smoke):
        paths.append(Path(module.__file__))
    return {p.resolve().relative_to(PROJECT_ROOT).as_posix(): sha256(p) for p in paths}


def run(cfg, *, action=None, seed=None, resume=None, pause_after_step=None):
    action = action or cfg["action"]
    if action not in ("check", "train", "resume") or (action == "resume") != bool(resume):
        raise ValueError("resume 操作须提供原 latest.pt")
    if resume and (seed is None or Path(resume).name != "latest.pt"):
        raise ValueError("恢复只接受明确单个种子及其 latest.pt")
    if seed is not None and seed not in cfg["seeds"]:
        raise ValueError("种子不在冻结协议")
    if pause_after_step is not None and (pause_after_step < 1 or seed is None or action == "check"):
        raise ValueError("暂停须选择单个训练种子和正步数")
    root = resolved_root(cfg)
    output = root / cfg["output"]
    cache = root / cfg["cache"]
    run_id = f"n20_hivt_{action}_{uuid4().hex}"
    directory = output / run_id
    directory.mkdir(parents=True, exist_ok=False)
    print(f"N20 {action} {directory}", flush=True)
    status = {"run_id": run_id, "action": action, "status": "running", "started": datetime.now(timezone.utc).isoformat()}
    write_json(directory / "status.json", status)
    try:
        from .hivt_data import HiVTData
        from .baselines.hivt_adapter import HiVTAdapter, upstream_identity

        official = upstream_identity()
        if official["commit"] != SOURCE_COMMIT:
            raise ValueError("官方 HiVT 版本与冻结的作者提交不符")
        device = select_device("cuda:0", torch)
        budget = load_smoke_config(BUDGET)["training_budget"]
        data = {role: HiVTData(cache, role) for role in ("train", "model_val")}
        identity = check_bank(data["train"], data["model_val"], cfg["cache_sha256"])
        identity["manifest_sha256"] = sha256(cache / "manifest.json")
        identity["cache"] = str(cache)
        environment = inventory(torch, device)
        sources = training_identity()
        model_kwargs = {key: cfg[key] for key in MODEL_KEYS}
        model_factory = lambda: HiVTAdapter(**model_kwargs)
        write_json(directory / "environment.json", environment)
        common = {"budget": budget, "recipe": {k: cfg[k] for k in ("epochs", "batch_size", "learning_rate",
                                                                    "weight_decay", "gradient_clip", *MODEL_KEYS)},
                  "data": identity, "official": official, "source_files": sources,
                  "environment": {key: environment[key] for key in ("torch", "cuda_build", "cudnn", "name", "capability")},
                  "normalization": "N04 metric coordinates relative to each target anchor; no fitted validation statistics"}
        # TorchVersion 等运行时类型以普通 JSON 标量进入安全 weights_only 检查点。
        common = json.loads(json.dumps(common, ensure_ascii=False, allow_nan=False))
        write_json(directory / "manifest.json", {"config": cfg, "run_id": run_id, "source": _source_identity(PROJECT_ROOT),
                                                "contract": common, "resume": str(resume) if resume else None})
        results = []
        with execution_lock(root / "artifacts/节点资料/N17_检测器比较/.gpu_0.lock"):
            torch.cuda.set_per_process_memory_fraction(min(1., budget["max_gpu_allocator_mib"] * 1024**2 /
                                                           environment["total_bytes"]), device)
            if action == "check":
                seed_everything(cfg["seeds"][0], torch)
                sample_model = model_factory().to(device).eval()
                with torch.inference_mode():
                    probe, origin = forward_targets(sample_model, data["model_val"], np.arange(1))
                results.append({"key": data["model_val"].keys[0], "shape": list(probe.xy.shape),
                                "weight_sum": float(probe.weights.sum()), "origin_m": origin.tolist(),
                                "parameters": sum(p.numel() for p in sample_model.parameters()),
                                "optimizer_updates": 0})
            else:
                for selected in cfg["seeds"] if seed is None else (seed,):
                    result = train_seed(cfg, data["train"], data["model_val"], model_factory,
                                        directory / f"seed_{selected}", device, {**common, "seed": selected},
                                        resume=resume, pause_after_step=pause_after_step)
                    results.append(result)
        status.update(status="checked" if action == "check" else results[-1]["status"], results=results)
    except BaseException as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        status["finished"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "status.json", status)
        write_json(directory / "evidence_index.json", {p.relative_to(directory).as_posix(): sha256(p)
                   for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "evidence_index.json"})
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--action", choices=("check", "train", "resume"))
    parser.add_argument("--seed", type=int, choices=(17, 29, 43))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--pause-after-step", type=int)
    args = parser.parse_args(argv)
    return run(read_config(args.config), action=args.action, seed=args.seed, resume=args.resume,
               pause_after_step=args.pause_after_step)
