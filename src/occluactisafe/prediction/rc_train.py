"""N21 真实 TFD 训练。固定 N07 目标和批次，复用 N05/N20 导出及检查点契约。"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import numpy as np
import torch
import yaml

from occluactisafe.common.config import PROJECT_ROOT, _UniqueLoader
from occluactisafe.common.device import inventory, seed_everything, select_device
from occluactisafe.common.device_smoke import load_smoke_config
from occluactisafe.common.run_manifest import _source_identity
from occluactisafe.experiments.detector_server import execution_lock
from .evaluate import sha256, write_json
from .hivt_train import BUDGET, evaluate, preserve_best, resumed_elapsed, write_table
from .rc_stgt import TARGET_FRAME_MIN_SPEED_MPS
from .telemetry import StepLog
from .train import enforce_budget, load_checkpoint, rng_state, restore_rng, save_checkpoint, working_set_bytes
from .training_plots import render_training_plots


CONFIG = PROJECT_ROOT / "configs/experiments/tfd_rc_stgt.yaml"
MODEL_FIELDS = ("historical_steps", "future_steps", "num_modes", "hidden_dim", "map_features", "dropout",
                "attention_heads", "ffn_dim", "temporal_layers", "spatial_layers", "neighbor_radius_m")
SCHEDULE_FIELDS = ("learning_rate", "warmup_epochs", "warmup_start_ratio", "cosine_min_lr", "schedule_epochs")
COMPARISON_DECODERS = {"constant_lr": "direct", "incremental": "incremental", "velocity_residual": "velocity_residual",
                       "endpoint_supervision": "velocity_residual", "target_frame_residual": "target_frame_residual"}


def comparison_config(base, arm):
    """从冻结 N21 配方构造指定对照，保留原任务与检查点的日程。"""
    if arm not in COMPARISON_DECODERS:
        raise ValueError("未知的开发对照")
    if base != read_config(CONFIG):
        raise ValueError("开发对照须继承冻结 N21 原配方")
    config = {**base, "comparison_arm": arm, "schedule_kind": "constant", "decoder": COMPARISON_DECODERS[arm],
              "future_dt_s": 0.1}
    if arm in ("endpoint_supervision", "target_frame_residual"):
        config["endpoint_loss_weight"] = .25
    if arm == "target_frame_residual":
        config["target_frame_min_speed_mps"] = TARGET_FRAME_MIN_SPEED_MPS
    return config


def validate_target_frame_recipe(recipe):
    arm = recipe.get("comparison_arm")
    decoder = recipe.get("decoder")
    speed = recipe.get("target_frame_min_speed_mps")
    if "target_frame_residual" not in (arm, decoder):
        if "target_frame_min_speed_mps" in recipe:
            raise ValueError("仅目标行进系解码可声明 target_frame_min_speed_mps")
        return
    if arm != decoder:
        raise ValueError("目标行进系的 comparison_arm 与 decoder 不一致")
    if isinstance(speed, bool) or speed != TARGET_FRAME_MIN_SPEED_MPS:
        raise ValueError("target_frame_min_speed_mps 与冻结速度阈值不符")
    if recipe.get("endpoint_loss_weight") != .25:
        raise ValueError("目标行进系的终点监督权重与冻结配方不符")


def read_config(path=CONFIG):
    path = Path(path)
    with (path if path.is_absolute() else PROJECT_ROOT / path).open(encoding="utf-8") as stream:
        cfg = yaml.load(stream, Loader=_UniqueLoader)
    if (cfg["epochs"], cfg["batch_size"], cfg["seeds"]) != (3, 64, [17, 29, 43]):
        raise ValueError("正式输入须保持 N07/N20 三轮、有效batch64和原三种子")
    if not 1 <= cfg["microbatch_size"] <= cfg["batch_size"]:
        raise ValueError("物理微批大小超出有效批量")
    if (cfg["hidden_dim"], cfg["map_features"], cfg["historical_steps"], cfg["future_steps"], cfg["num_modes"]) != (128, 12, 50, 50, 6):
        raise ValueError("正式模型宽度、地图维度、时域或模态不同")
    if cfg["warmup_epochs"] != 5 or cfg["schedule_epochs"] <= cfg["warmup_epochs"]:
        raise ValueError("学习率日程须先执行五轮线性预热")
    return cfg


def learning_rate(cfg, step, batches):
    """step 是即将完成的更新号，从 1 开始。恢复时直接由原始累计更新号重建。"""
    if cfg.get("schedule_kind") == "constant":
        if batches < 1 or not 1 <= step <= cfg["epochs"] * batches + 1:
            raise ValueError("固定学习率日程的更新号越界")
        return cfg["learning_rate"]
    warm = cfg["warmup_epochs"] * batches
    total = cfg["schedule_epochs"] * batches
    if not 1 <= step <= total or not 1 <= warm < total:
        raise ValueError("优化步序或预热/余弦日程非法")
    peak = cfg["learning_rate"]
    start = peak * cfg["warmup_start_ratio"]
    if step <= warm:
        return start + (peak - start) * (step - 1) / max(1, warm - 1)
    alpha = (step - warm) / (total - warm)
    floor = cfg["cosine_min_lr"]
    return floor + .5 * (peak - floor) * (1. + math.cos(math.pi * alpha))


def device_inputs(batch, device):
    return {key: torch.as_tensor(value, device=device) for key, value in batch.items() if key != "target_origin"}


class TargetView(torch.nn.Module):
    """将全场输出中的指定目标交给既有 N20/N05 评分器。权重始终保存原生 RCSTGT。"""
    def __init__(self, model, cfg):
        super().__init__()
        self.network = model
        self.future_steps = cfg["future_steps"]
        self.num_modes = cfg["num_modes"]

    def forward(self, batch):
        from types import SimpleNamespace
        device = next(self.network.parameters()).device
        output = self.network(device_inputs(batch, device))
        return SimpleNamespace(xy=output["pred"][:, 0], logits=output["mode_logits"][:, 0],
                               valid=output["prediction_valid"][:, 0], weights=output["weights"][:, 0])


def optimize_batch(model, loss_fn, optimizer, bank, ids, cfg, device):
    """完整监督目标等权；尾批使用其真实分母，微批只改变一次联立更新的显存开销。"""
    optimizer.zero_grad(set_to_none=True)
    totals = dict(loss=0., regression_loss=0., classification_loss=0., train_minADE_m=0.)
    if "endpoint_loss_weight" in cfg:
        totals["endpoint_loss"] = 0.
    for offset in range(0, len(ids), cfg["microbatch_size"]):
        indices = ids[offset:offset + cfg["microbatch_size"]]
        batch = bank.inputs(indices)
        output = model(device_inputs(batch, device))
        truth, mask = bank.labels(indices)
        if not mask.all() or not bool(output["prediction_valid"][:, 0].all()):
            raise ValueError("正式冻结目标缺少合法历史或完整50步监督，跳过本次更新")
        relative = torch.as_tensor(truth - batch["target_origin"][:, None], dtype=output["pred"].dtype, device=device)
        loss_options = {"endpoint_weight": cfg["endpoint_loss_weight"]} if "endpoint_loss_weight" in cfg else {}
        loss, terms = loss_fn(output, relative, torch.as_tensor(mask, dtype=torch.bool, device=device), **loss_options)
        if loss is None or terms["valid_targets"] != len(indices) or not bool(torch.isfinite(loss)):
            raise ValueError("有效监督目标或训练损失不符合冻结协议")
        weight = len(indices) / len(ids)
        (loss * weight).backward()
        for field, value in (("loss", float(loss.detach())), ("regression_loss", terms["reg"]),
                             ("classification_loss", terms["mode"]), ("train_minADE_m", terms["train_minADE"])):
            totals[field] += weight * value
        if "endpoint_loss_weight" in cfg:
            totals["endpoint_loss"] += weight * terms["endpoint_loss"]
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {**totals, "gradient_norm_before_clip": float(norm)}


def plots(directory):
    gallery = directory / "中文图集"
    gallery.mkdir(exist_ok=True)
    names = {"step_training": "逐步损失与训练误差", "step_optimization": "逐步梯度与学习率",
             "step_resources": "逐步耗时和资源", "epoch_validation": "逐轮完整验证"}
    state = rng_state()
    try:
        with tempfile.TemporaryDirectory(dir=gallery) as tmp:
            rendered = render_training_plots(directory, output_dir=tmp)
            assets = []
            for record in rendered["images"]:
                source = Path(tmp) / record["file"]
                target = gallery / (names[source.stem] + source.suffix)
                source.replace(target)
                assets.append({"path": target.name, "sha256": record["sha256"]})
            write_json(gallery / "训练图表来源与哈希.json",
                       {"assets": assets, "sources": rendered["sources"], "smoothing": False, "downsampling": False})
    finally:
        restore_rng(state)


def train_seed(cfg, train, val, model_factory, loss_fn, dest, device, contract, *, resume=None, pause_after_step=None):
    dest.mkdir()
    started = time.perf_counter()
    seed = contract["seed"]
    seed_everything(seed, torch)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = model_factory().to(device)
    view = TargetView(model, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    batches = math.ceil(len(train) / cfg["batch_size"])
    progress = dict(epoch=0, next_batch=0, steps=0, elapsed_seconds=0., curve=[], best_score=None, best_sha256=None,
                    best_replay_sample=None, step_log_prefix_sha256=None, epoch_loss_sum=0., epoch_grad_max=0.,
                    bad_epochs=0, schedule={"completed_updates": 0, "last_lr": None, "next_lr": learning_rate(cfg,1,batches)})
    if resume:
        progress = load_checkpoint(resume, model, optimizer, contract)
        progress["elapsed_seconds"] = resumed_elapsed(resume, progress)
        expected = learning_rate(cfg, progress["steps"] + 1, batches)
        if progress["schedule"]["completed_updates"] != progress["steps"] or progress["schedule"]["next_lr"] != expected:
            raise ValueError("检查点学习率日程与下一更新不一致")
        if progress["best_sha256"]:
            source = Path(resume).parent / f"best_{progress['best_sha256']}.pt"
            if sha256(source) != progress["best_sha256"]:
                raise ValueError("检查点引用的最佳轮权重改变")
            preserve_best(source, dest / source.name)
            preserve_best(source, dest / "best.pt")
        if progress["curve"]:
            write_table(dest / "epoch_metrics.csv", progress["curve"])
    prior = progress["elapsed_seconds"]
    budget = contract["budget"]

    def elapsed():
        return prior + time.perf_counter() - started

    def guard():
        enforce_budget(budget, started, prior, dest)
        if device.type == "cuda" and torch.cuda.max_memory_reserved(device) > budget["max_gpu_allocator_mib"] * 1024**2:
            raise RuntimeError("单种子峰值显存超出 N06 预算")

    def snapshot(name):
        progress["elapsed_seconds"] = elapsed()
        save_checkpoint(dest / name, model, optimizer, contract, progress)

    log = StepLog(dest / "step_metrics.csv", source=Path(resume).parent/"step_metrics.csv" if resume else None,
                  steps=progress["steps"], prefix_sha256=progress["step_log_prefix_sha256"],
                  extra_metrics=("endpoint_loss",) if "endpoint_loss_weight" in cfg else ())
    active = 0
    attempted_ids = []
    boundary = True
    try:
        snapshot("latest.pt")
        for epoch in range(progress["epoch"], cfg["epochs"]):
            model.train()
            order = np.random.default_rng(seed + epoch).permutation(len(train))
            for bi in range(progress["next_batch"], batches):
                guard()
                step = progress["steps"] + 1
                if step > budget["max_optimizer_steps"]:
                    raise RuntimeError("超出 N06 优化步数上限")
                ids = order[bi*cfg["batch_size"]:(bi+1)*cfg["batch_size"]]
                rate = learning_rate(cfg, step, batches)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tick = time.perf_counter()
                active = len(ids)
                attempted_ids = ids.tolist()
                terms = optimize_batch(model, loss_fn, optimizer, train, ids, cfg, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                log.append({**terms, "global_step": step, "epoch": epoch+1, "batch_index": bi+1, "target_count": len(ids),
                            "learning_rate": rate, "step_seconds": time.perf_counter()-tick, "elapsed_seconds": elapsed(),
                            "host_working_set_mib": working_set_bytes()/1024**2,
                            "gpu_allocated_mib": torch.cuda.memory_allocated(device)/1024**2 if device.type=="cuda" else None,
                            "gpu_reserved_mib": torch.cuda.memory_reserved(device)/1024**2 if device.type=="cuda" else None,
                            "batch_target_indices": json.dumps(ids.tolist(), separators=(",",":"))})
                progress.update(steps=step, next_batch=bi+1, step_log_prefix_sha256=log.sha256,
                                schedule={"completed_updates":step, "last_lr":rate, "next_lr":learning_rate(cfg,step+1,batches)},
                                epoch_loss_sum=progress["epoch_loss_sum"]+terms["loss"],
                                epoch_grad_max=max(progress["epoch_grad_max"],terms["gradient_norm_before_clip"]))
                active = 0
                attempted_ids = []
                if step % 200 == 0 or step == pause_after_step:
                    snapshot("latest.pt")
                    print(f"N21 seed={seed} step={step} lr={rate:.9g} loss={terms['loss']:.5f}", flush=True)
                if step == pause_after_step:
                    plots(dest)
                    result=dict(status="paused",seed=seed,steps=step,wall_seconds=elapsed(),latest_sha256=sha256(dest/"latest.pt"))
                    write_json(dest/"result.json",result)
                    return result
            validation = evaluate(view, val, cfg["batch_size"], guard=guard)
            metrics = validation["overall"]
            if metrics["scored"] != len(val):
                raise ValueError("N21 全验证监督目标不完整")
            score = metrics["minADE_m"]
            improved = progress["best_score"] is None or score < progress["best_score"]
            boundary = False
            progress["curve"].append({"epoch":epoch+1,"steps":progress["steps"],
                                      "train_loss":progress["epoch_loss_sum"]/progress["next_batch"],
                                      "gradient_norm_max":progress["epoch_grad_max"],**metrics})
            progress.update(epoch=epoch+1,next_batch=0,epoch_loss_sum=0.,epoch_grad_max=0.,
                            bad_epochs=0 if improved else progress["bad_epochs"]+1)
            if improved:
                progress.update(best_score=score,best_replay_sample=validation["replay_sample"])
                snapshot("best.pt")
                digest = sha256(dest/"best.pt")
                preserve_best(dest/"best.pt",dest/f"best_{digest}.pt")
                progress["best_sha256"] = digest
            snapshot("latest.pt")
            boundary = True
            write_table(dest/"epoch_metrics.csv",progress["curve"])
            print(f"N21 seed={seed} epoch={epoch+1} model_val minADE={score:.5f} m",flush=True)
        boundary = False
        if sha256(dest/"best.pt") != progress["best_sha256"]:
            raise ValueError("最后续点与最佳轮权重身份不同")
        load_checkpoint(dest/"best.pt",model,None,contract)
        final=evaluate(view,val,cfg["batch_size"],save_dir=dest,guard=guard)
        if final["replay_sample"] != progress["best_replay_sample"] or abs(final["overall"]["minADE_m"]-progress["best_score"]) > 1e-9:
            raise ValueError("重载的六模态轨迹、logits 或完整验证结果不一致")
        plots(dest)
        guard()
        result=dict(status="completed",seed=seed,steps=progress["steps"],epochs=progress["epoch"],metrics=final,
                    schedule=progress["schedule"],wall_seconds=elapsed(),step_log_prefix_sha256=log.sha256,
                    parameters=sum(p.numel() for p in model.parameters()),checkpoint_reload_equal=True,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None,
                    best_sha256=progress["best_sha256"],latest_sha256=sha256(dest/"latest.pt"),
                    predictions_sha256=sha256(dest/"validation_predictions.npz"),per_agent_sha256=sha256(dest/"per_agent_metrics.csv"))
        write_json(dest/"result.json",result)
        return result
    except BaseException as exc:
        checkpoint_error=None
        if boundary and not active and progress["steps"]==log.rows:
            try:snapshot("latest.pt")
            except Exception as save_error:checkpoint_error=repr(save_error)
        write_json(dest/"failure.json",dict(error=repr(exc),last_logged_step=log.rows,active_batch_size=active,
                                            attempted_target_indices=attempted_ids,epoch_index=progress["epoch"],
                                            next_batch=progress["next_batch"],elapsed_seconds=elapsed(),
                                            checkpoint_error=checkpoint_error))
        try:plots(dest)
        except Exception as plot_error:write_json(dest/"plot_failure.json",dict(error=repr(plot_error)))
        raise
    finally:
        log.close()


def run(cfg, *, action=None, seed=None, resume=None, pause_after_step=None):
    validate_target_frame_recipe(cfg)
    action=action or cfg["action"]
    if action not in ("check","train","resume") or (action=="resume") != bool(resume):
        raise ValueError("恢复操作必须指定对应的 latest.pt")
    if seed is not None and seed not in cfg["seeds"]:
        raise ValueError("未知种子")
    if resume and (seed is None or Path(resume).name != "latest.pt"):
        raise ValueError("恢复须选择单个原种子和最后一致检查点")
    if pause_after_step is not None and (seed is None or action=="check" or pause_after_step<1):
        raise ValueError("受控暂停须选择单个训练种子和正数步号")
    root=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT",cfg["dataset_root"]))
    if not root.is_absolute():
        raise ValueError("数据集根须为绝对路径")
    cache=root/cfg["cache"]
    label = cfg.get("comparison_arm")
    prefix = f"n21_rc_comparison_{label}" if label else "n21_rc_stgt"
    directory=root/cfg["output"]/f"{prefix}_{action}_{uuid4().hex}"
    directory.mkdir(parents=True,exist_ok=False)
    print(f"N21 {action} {directory}",flush=True)
    status={"status":"running","run_id":directory.name,"action":action,
            "requested_seeds":list(cfg["seeds"] if seed is None else (seed,)), "pause_after_step":pause_after_step}
    write_json(directory/"status.json",status)
    try:
        from . import rc_data, rc_stgt
        from . import rc_lane_relations, hivt_data
        from .hivt_train import check_bank
        from . import hivt_train, losses, train as trainer, telemetry, training_plots
        from occluactisafe.evaluation import prediction_metrics
        from occluactisafe.common import device as device_module, device_smoke
        banks={r:rc_data.RCData(cache,r) for r in ("train","model_val")}
        expected_cache=cfg.get("cache_sha256")
        if action!="check" and not expected_cache:
            raise ValueError("正式训练须先在配方登记已实核的 N21 缓存 SHA-256")
        ident=check_bank(banks["train"],banks["model_val"],expected_cache or banks["train"].cache_sha256)
        ident.update(cache=str(cache),manifest_sha256=sha256(cache/"manifest.json"))
        dependency=banks["train"].manifest["identity"]["dependencies"]
        base=check_bank(banks["train"].base,banks["model_val"].base,dependency["n20_data_sha256"])
        if sha256(banks["train"].base.root/"manifest.json")!=dependency["n20_manifest_sha256"]:
            raise ValueError("源 N20 目标及监督缓存清单改变")
        ident["inherited_data"]=base
        device=select_device("cuda:0",torch)
        env=inventory(torch,device)
        write_json(directory/"environment.json",env)
        budget=load_smoke_config(BUDGET)["training_budget"]
        model_args={k:cfg[k] for k in MODEL_FIELDS}
        if label:
            model_args.update(decoder=cfg["decoder"], future_dt_s=cfg["future_dt_s"])
        model_factory=lambda:rc_stgt.RCSTGT(**model_args)
        paths={Path(m.__file__).resolve() for m in (
            rc_data,rc_lane_relations,hivt_data,rc_stgt,hivt_train,losses,trainer,telemetry,training_plots,
            prediction_metrics,device_module,device_smoke)}
        paths.update((Path(__file__).resolve(),CONFIG,BUDGET))
        paths.update(p for name in ("source_fusion","temporal","spatial","map_encoder") if (p:=Path(__file__).with_name(name+".py")).is_file())
        recipe_keys=("batch_size","microbatch_size","epochs","weight_decay","gradient_clip",*MODEL_FIELDS,*SCHEDULE_FIELDS)
        recipe = {k:cfg[k] for k in recipe_keys}
        if label:
            for key in SCHEDULE_FIELDS[1:]:
                del recipe[key]
            recipe.update({k:cfg[k] for k in ("comparison_arm","schedule_kind","decoder","future_dt_s")})
            if "endpoint_loss_weight" in cfg:
                recipe["endpoint_loss_weight"] = cfg["endpoint_loss_weight"]
            if label == "target_frame_residual":
                recipe["target_frame_min_speed_mps"] = cfg["target_frame_min_speed_mps"]
        contract={"data":ident,"budget":budget,"recipe":recipe,
                  "source_files":{p.relative_to(PROJECT_ROOT).as_posix():sha256(p) for p in sorted(paths)},
                  "environment":{k:env[k] for k in ("torch","cuda_build","cudnn","name","capability")},
                  "label":"TFD offline annotation histories; available vehicle and roadside measurements with source masks",
                  "selection":"full model_val minADE_m; retain earliest tie", "patience":10}
        contract=json.loads(json.dumps(contract,ensure_ascii=False,allow_nan=False))
        write_json(directory/"manifest.json",dict(config=cfg,run_id=directory.name,source=_source_identity(PROJECT_ROOT),
                   contract=contract,resume=str(resume) if resume else None))
        results=[]
        with execution_lock(root/"artifacts/节点资料/N17_检测器比较/.gpu_0.lock"):
            torch.cuda.set_per_process_memory_fraction(min(1.,budget["max_gpu_allocator_mib"]*1024**2/env["total_bytes"]),device)
            if action=="check":
                seed_everything(cfg["seeds"][0],torch)
                model=model_factory().to(device).eval()
                with torch.inference_mode():
                    out=TargetView(model,cfg)(banks["model_val"].inputs(np.arange(1)))
                if out.xy.shape!=(1,6,50,2) or not bool(out.valid.all()) or not bool(torch.isfinite(out.xy).all()) or not bool(torch.allclose(out.weights.sum(-1),torch.ones_like(out.weights.sum(-1)))):
                    raise ValueError("真实样例形状、权重或有效性异常")
                results.append(dict(key=banks["model_val"].keys[0],shape=list(out.xy.shape),
                                    weight_sum=float(out.weights.sum()),parameters=sum(p.numel() for p in model.parameters()),
                                    optimizer_updates=0))
            else:
                for selected in cfg["seeds"] if seed is None else (seed,):
                    result=train_seed(cfg,banks["train"],banks["model_val"],model_factory,rc_stgt.scene_loss,
                                      directory/f"seed_{selected}",device,{**contract,"seed":selected},
                                      resume=resume,pause_after_step=pause_after_step)
                    results.append(result)
        status.update(status="checked" if action=="check" else results[-1]["status"],results=results)
    except BaseException as exc:
        status.update(status="failed",error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        write_json(directory/"status.json",status)
        write_json(directory/"evidence_index.json",{p.relative_to(directory).as_posix():sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()})
    return directory


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default=str(CONFIG))
    parser.add_argument("--action",choices=("check","train","resume"))
    parser.add_argument("--seed",type=int,choices=(17,29,43))
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--pause-after-step",type=int)
    parser.add_argument("--comparison-arm",choices=tuple(COMPARISON_DECODERS),help="选择独立的三种子开发对照")
    args=parser.parse_args(argv)
    cfg = read_config(args.config)
    if args.comparison_arm:
        cfg = comparison_config(cfg, args.comparison_arm)
    return run(cfg,action=args.action,seed=args.seed,resume=args.resume,pause_after_step=args.pause_after_step)
