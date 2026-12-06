"""N22 TFD 验证矩阵。默认只检查；首项与剩余 17 项各在明确的操作下顺序运行。"""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml

from occluactisafe.common.config import PROJECT_ROOT, _UniqueLoader
from occluactisafe.common.device import inventory, seed_everything, select_device
from occluactisafe.common.run_manifest import _source_identity
from occluactisafe.evaluation.hivt_result_audit import SEEDS, audit_updates, identity, read, require, table
from occluactisafe.evaluation.prediction_matrix_scores import dispersion, reference, verified
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.prediction_ablation import ARMS, make_variant
from occluactisafe.experiments.prediction_matrix_baselines import baseline_rows, learned_row, ledger
from occluactisafe.prediction import rc_train
from occluactisafe.prediction.evaluate import sha256, write_json
from occluactisafe.prediction.hivt_train import check_bank
from occluactisafe.prediction.rc_data import RCData
from occluactisafe.prediction.rc_stgt import scene_loss


CONFIG = PROJECT_ROOT / "configs/experiments/prediction_matrix.yaml"
CASES = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
ADDITIONAL_SOURCES = (
    "docs/N22预测比较与消融协议.md", "configs/experiments/prediction_matrix.yaml",
    "src/occluactisafe/experiments/prediction_ablation.py", "src/occluactisafe/experiments/prediction_matrix.py",
    "src/occluactisafe/experiments/prediction_matrix_baselines.py",
    "src/occluactisafe/evaluation/prediction_matrix_scores.py", "src/occluactisafe/evaluation/hivt_result_audit.py",
    "src/occluactisafe/prediction/evaluate.py", "src/occluactisafe/experiments/detector_server.py")


def publish(path, value):
    tmp = path.with_name(path.name + ".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def read_config(path=CONFIG):
    with Path(path).open(encoding="utf-8") as stream:
        cfg = yaml.load(stream, Loader=_UniqueLoader)
    require(tuple(cfg["arms"]) == ARMS and tuple(cfg["seeds"]) == SEEDS
            and cfg["action"] == "check", "冻结矩阵、种子或默认操作有变")
    return cfg


def inherited_contract(root, cfg):
    _, index = ledger(root, cfg, "full")
    relative = str(Path(index["primary"]["17"]["path"]).parent.joinpath("manifest.json").as_posix())
    digest = next(item["sha256"] for item in index["files"] if item["path"] == relative)
    inherited = read(verified(root / "artifacts" / relative, digest))["contract"]
    for relative, expected in inherited["source_files"].items():
        verified(PROJECT_ROOT / relative, expected)
    sources = dict(inherited["source_files"])
    sources.update({name: sha256(PROJECT_ROOT / name) for name in ADDITIONAL_SOURCES})
    return {**inherited, "source_files": sources, "full_manifest_sha256": digest}


def measurement_groups(bank, truth):
    vehicle = bank.arrays["known_bits"][:, 0, :, 0] & 1
    require(vehicle.all(), "冻结目标缺少车端历史，须保留原分母排查")
    road = (bank.arrays["known_bits"][:, 0, :, 1] & 1).any(axis=1)
    # 位移仅用于预测结束后的离线分层，禁止传入模型。
    origin = bank.base.inputs(slice(None))["target_origin"]
    distance = np.linalg.norm(truth[:, -1] - origin, axis=1)
    return {"vehicle_history_only": ~road, "both_source_history": road,
            "endpoint_0_to_2m": distance < 2., "endpoint_2_to_10m": (distance >= 2.) & (distance < 10.),
            "endpoint_10m_plus": distance >= 10.}


def inputs(root, cfg, recipe):
    inherited = inherited_contract(root, cfg)
    data = inherited["data"]
    train, val = (RCData(root / recipe["cache"], role) for role in ("train", "model_val"))
    check_bank(train, val, data["cache_sha256"])
    check_bank(train.base, val.base, data["inherited_data"]["cache_sha256"])
    verified(train.root / "manifest.json", data["manifest_sha256"])
    verified(train.base.root / "manifest.json", train.manifest["identity"]["dependencies"]["n20_manifest_sha256"])
    n07, _ = ledger(root, cfg, "gru")
    keys, truth = reference(n07)
    require(list(map(identity, keys)) == list(map(identity, val.keys)), "验证目标身份与N07不同")
    require(list(map(identity, read(n07 / "train_targets.json"))) == list(map(identity, train.keys)),
            "训练目标及原序与N07不同")
    require(np.array_equal(truth, val.labels(slice(None))[0]) and val.labels(slice(None))[1].all(),
            "验证监督与N07不同")
    require((train.arrays["known_bits"][:, 0, :, 0] & 1).all(), "训练存在缺车端历史的目标")
    return inherited, train, val, keys, truth, measurement_groups(val, truth)


def certified(directory, row):
    for file, expected in row["source_sha256"].items():
        verified(directory / file, expected)


def verify_new(arm, seed, directory, keys, truth, strata, recipe, contract):
    result = read(directory / "result.json")
    steps = table(directory / "step_metrics.csv")
    trace = audit_updates(steps, seed, contract["data"]["train_targets"], recipe["epochs"], recipe["batch_size"],
                          lambda step: rc_train.learning_rate(recipe, step, 413), contract["budget"])
    require(trace["step_log_prefix_sha256"] == result["step_log_prefix_sha256"], "训练逐步日志前缀有变")
    require(trace["optimizer_steps"] == 1239 and trace["target_exposures"] == 79239
            and result["wall_seconds"] <= contract["budget"]["max_wall_seconds"], "单个消融的步数、曝光、墙钟预算有变")
    source = {name: result[key] for name, key in (("validation_predictions.npz", "predictions_sha256"),
              ("per_agent_metrics.csv", "per_agent_sha256"), ("best.pt", "best_sha256"), ("latest.pt", "latest_sha256"))}
    for file in ("step_metrics.csv", "epoch_metrics.csv", "result.json"):
        source[file] = sha256(directory / file)
    report = learned_row(arm, seed, directory, keys, truth, budget=contract["budget"],
                         recipe=contract["recipe"], extra_hashes=source, strata=strata)
    report["updates"] = trace
    gallery = directory / "中文图集/训练图表来源与哈希.json"
    images = read(gallery)
    require(len(images["assets"]) == 8, "逐步/逐轮图集不完整")
    for entry in images["assets"]:
        verified(gallery.parent / entry["path"], entry["sha256"])
    report["source_sha256"]["中文图集/训练图表来源与哈希.json"] = sha256(gallery)
    for name, digest in images["sources"].items():
        verified(directory / name, digest)
    return report


def pending(directory, done):
    require(len(done) <= len(CASES) and [(r["arm"], r["seed"]) for r in done] == list(CASES[:len(done)]),
            "已审计的矩阵不是预登记队列的前缀")
    for row in done:
        case_dir = directory / row["arm"] / f"seed_{row['seed']}"
        require(str(case_dir) == row["directory"], "已完成条目的归档地址有变")
        certified(case_dir, row)
    return CASES[len(done):]


def run(cfg, *, action=None, existing=None):
    action = action or cfg["action"]
    require(action in ("check", "first", "continue") and (action == "continue") == bool(existing),
            "继续队列时须明确指定原矩阵目录")
    root = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", cfg["dataset_root"]))
    require(root.is_absolute(), "数据集根必须为绝对路径")
    output = (root / cfg["output"]).resolve()
    recipe = rc_train.read_config(verified(PROJECT_ROOT / cfg["recipe"], cfg["recipe_sha256"]))
    directory = Path(existing).resolve() if existing else output / ("n22_tfd_" + ("check_" if action == "check" else "matrix_") + uuid4().hex)
    require(directory.parent == output and (not existing or directory.name.startswith("n22_tfd_matrix_")), "运行目录超出 N22 矩阵")
    if not existing:
        directory.mkdir(parents=True, exist_ok=False)
    print(f"N22 {action} {directory}", flush=True)
    state_path = directory / "status.json"
    state = read(state_path) if existing else {"run_id": directory.name, "status": "created", "completed": []}
    require(not existing or state["status"] == "first_verified", "只接续已单独核验首项且未开始后续训练的矩阵")
    lock = root / "artifacts/节点资料/N17_检测器比较/.gpu_0.lock"
    with execution_lock(lock):
        try:
            contract, train, val, keys, truth, strata = inputs(root, cfg, recipe)
            device = select_device("cuda:0", torch)
            env = inventory(torch, device)
            require(all(env[k] == v for k, v in contract["environment"].items()), "设备或软件与完整RC训练身份不一致")
            budget = contract["budget"]
            torch.cuda.set_per_process_memory_fraction(min(1., budget["max_gpu_allocator_mib"] * 1024**2 / env["total_bytes"]), device)
            model_args = {k: recipe[k] for k in rc_train.MODEL_FIELDS}
            manifest = directory / "manifest.json"
            if existing:
                require(read(manifest)["contract"] == contract, "恢复期间数据、源码或实验协议有变")
            else:
                publish(manifest, {"config": cfg, "contract": contract, "source": _source_identity(PROJECT_ROOT),
                                   "cases": CASES, "category_counts": {str(c): sum(k["category"] == c for k in keys)
                                   for c in sorted({k["category"] for k in keys})},
                                   "strata": {name: int(mask.sum()) for name, mask in strata.items()}})
                publish(directory / "environment.json", env)
            state.update(status="running", action=action)
            publish(state_path, state)
            if action == "check":
                state["checks"] = []
                for arm in ARMS:
                    seed_everything(17, torch)
                    model = make_variant(arm, **model_args).to(device).eval()
                    with torch.inference_mode():
                        sample = rc_train.TargetView(model, recipe)(val.inputs([0]))
                    require(sample.xy.shape == (1, 6, 50, 2) and bool(sample.valid.all())
                            and bool(torch.isfinite(sample.xy).all()) and bool(torch.allclose(sample.weights.sum(-1),
                            torch.ones_like(sample.weights.sum(-1)))), f"{arm} 真实前向失败")
                    state["checks"].append({"arm": arm, "shape": list(sample.xy.shape), "updates": 0,
                                            "parameters": sum(p.numel() for p in model.parameters())})
                    del model
                state["status"] = "checked"
                return directory
            base_path = directory / "四类冻结基线评分.json"
            if not existing:
                publish(base_path, baseline_rows(root, cfg, keys, truth, strata))
                state["baseline_sha256"] = sha256(base_path)
            baseline = read(verified(base_path, state["baseline_sha256"]))
            unfinished = pending(directory, state["completed"])
            for arm, seed in (unfinished[:1] if action == "first" else unfinished):
                case = directory / arm
                case.mkdir(exist_ok=True)
                arm_contract = {**contract, "ablation": arm}
                if not (case / "manifest.json").exists():
                    publish(case / "manifest.json", {"contract": arm_contract, "matrix": directory.name,
                            "source": read(manifest)["source"]})
                    publish(case / "environment.json", env)
                require(read(case / "manifest.json")["contract"] == arm_contract, "同臂训练契约有变")
                state.update(active={"arm": arm, "seed": seed})
                publish(state_path, state)
                dest = case / f"seed_{seed}"
                print(f"N22 {arm} seed={seed} starting", flush=True)
                rc_train.train_seed(recipe, train, val, lambda: make_variant(arm, **model_args), scene_loss,
                                    dest, device, {**arm_contract, "seed": seed})
                row = verify_new(arm, seed, dest, keys, truth, strata, recipe, arm_contract)
                publish(dest / "逐目标独立复核摘要.json", row)
                state["completed"].append(row)
                state["active"] = None
                publish(state_path, state)
                print(f"N22 verified {len(state['completed'])}/{len(CASES)}: {arm}/{seed}", flush=True)
            if action == "first":
                state["status"] = "first_verified"
            else:
                rows = [*baseline, *state["completed"]]
                summary = {arm: dispersion([r for r in rows if r["arm"] == arm])
                           for arm in ("cv", "gru", "hivt", "full", *ARMS)}
                publish(directory / "TFD验证矩阵.json", {"status": "completed", "runs": rows,
                        "summary": summary, "gpu_inference_latency": "separate N22 batch1 measurement",
                        "reference": "TFD model_val, 11808 frozen targets, 50 history + 50 future steps at 0.1s"})
                state["status"] = "completed"
            return directory
        except BaseException as exc:
            state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            publish(state_path, state)
            publish(directory / "evidence_index.json", {p.relative_to(directory).as_posix(): sha256(p)
                    for p in sorted(directory.rglob("*")) if p.is_file() and p != directory / "evidence_index.json"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "first", "continue"))
    parser.add_argument("--matrix-run", type=Path)
    args = parser.parse_args(argv)
    run(read_config(), action=args.action, existing=args.matrix_run)


if __name__ == "__main__":
    main()
