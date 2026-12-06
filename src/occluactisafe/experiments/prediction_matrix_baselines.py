"""复用已经冻结的 N05、N07、N20、N21 预测、权重与真实资源记录。"""
from occluactisafe.evaluation.hivt_result_audit import SEEDS, compare_scalars, read, require, table
from occluactisafe.evaluation.prediction_matrix_scores import (CV_CLASSES, cv_archive, score_arrays,
                                                              score_learned, verified)
from occluactisafe.prediction.baselines.gru import MultiModalGRU
from occluactisafe.prediction.evaluate import sha256


def ledger(root, cfg, arm):
    spec = cfg["baseline_ledgers"][arm]
    path = verified(root / "artifacts" / spec["path"], spec["sha256"])
    return path.parent, read(path)


def learned_row(arm, seed, directory, keys, truth, *, budget, recipe, extra_hashes, parameters=None, strata=None):
    result = read(directory / "result.json")
    require((result["epochs"], result["steps"], result["seed"]) == (3, 1239, seed), "未完成冻结的三轮训练")
    digests = {}
    for filename in ("best.pt", "latest.pt", "validation_predictions.npz", "per_agent_metrics.csv", "step_metrics.csv",
                     "epoch_metrics.csv", "result.json"):
        verified(directory / filename, extra_hashes[filename])
        digests[filename] = extra_hashes[filename]
    require(result["best_sha256"] == digests["best.pt"] and result["latest_sha256"] == digests["latest.pt"],
            "最佳或最终权重有变")
    scores = score_learned(directory, keys, truth, strata)
    return {"arm": arm, "seed": seed, "directory": str(directory), "metrics": scores,
            "parameters": parameters if parameters is not None else result["parameters"], "modes": 6,
            "reference": "TFD model_val", "target_exposures": 79239, "steps": 1239, "epochs": 3,
            "budget": budget, "recipe": recipe, "best_epoch": int(min(table(directory / "epoch_metrics.csv"),
                                                            key=lambda r: float(r["minADE_m"]))["epoch"]),
            "wall_seconds": result["wall_seconds"], "peak_reserved_bytes": result["peak_reserved_bytes"],
            "source_sha256": digests}


def baseline_rows(root, cfg, keys, truth, strata=None):
    rows = []
    cvdir, cvfiles = ledger(root, cfg, "cv")
    for f in ("metrics.json", "per_agent_metrics.csv", "predictions.csv"):
        verified(cvdir / f, cvfiles[f])
    all_rows = table(cvdir / "per_agent_metrics.csv")
    eligible = [r for r in all_rows if r["eligible"] == "True"]
    excluded = {(r["source_file"], r["track_id"]) for r in all_rows
                if r["eligible"] == "False" and r["status"] == "ineligible"}
    require(len(eligible) == len(keys) and len(excluded) + len(keys) == len(all_rows),
            "N05 非目标分母与冻结角色不同")
    require(not excluded & {(r["source_file"], str(r["track_id"])) for r in keys}, "CV 原角色重叠")
    pred, logits = cv_archive(cvdir / "predictions.csv", keys, excluded)
    metrics = score_arrays(keys, truth, pred, logits, eligible, cv=True, strata=strata)
    saved = read(cvdir / "metrics.json")
    compare_scalars(metrics["overall"], saved["overall"])
    for label, index in CV_CLASSES.items():
        if str(index) in metrics["categories"]:
            compare_scalars(metrics["categories"][str(index)], saved["groups"]["category:" + label])
    rows.append({"arm": "cv", "seed": None, "directory": str(cvdir), "metrics": metrics, "parameters": 0,
                 "reference": "TFD model_val", "modes": 1, "steps": 0, "target_exposures": 0, "epochs": 0,
                 "wall_seconds": None, "peak_reserved_bytes": None, "budget": None, "recipe": saved["protocol"],
                 "original_candidates": len(all_rows), "original_ineligible": len(excluded),
                 "source_sha256": {f: cvfiles[f] for f in ("metrics.json", "per_agent_metrics.csv", "predictions.csv")}})
    for arm in ("gru", "hivt", "full"):
        parent, files = ledger(root, cfg, arm)
        for seed in SEEDS:
            parameters = None
            if arm == "gru":
                directory = parent / f"seed_{seed}"
                source = {k.split("/", 1)[1]: v for k, v in files.items() if k.startswith(directory.name + "/")}
                recipe = read(verified(parent / "task_config.json", files["task_config.json"]))
                budget = recipe["budget"]
                network = MultiModalGRU(future_steps=50, **recipe["model"])
                parameters = sum(p.numel() for p in network.parameters())
            else:
                entry = files["primary"][str(seed)]
                directory = root / "artifacts" / entry["path"]
                records = [*entry["files"].values(), *entry.get("weights", {}).values()]
                source = {r["path"].split("/")[-1]: r["sha256"] for r in records}
                manifest = directory.parent / "manifest.json"
                # 三种子交付索引包含每次运行的完整源文件、配置及清单指纹。
                path = manifest.relative_to(root / "artifacts").as_posix()
                found = [r for r in files["files"] if r["path"] == path]
                require(len(found) == 1, f"{arm} 缺运行清单来源 {path}")
                contract = read(verified(manifest, found[0]["sha256"]))["contract"]
                recipe, budget = contract["recipe"], contract["budget"]
            rows.append(learned_row(arm, seed, directory, keys, truth, budget=budget, recipe=recipe,
                                    extra_hashes=source, parameters=parameters, strata=strata))
    return rows
