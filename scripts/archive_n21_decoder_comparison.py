"""核验 N21 解码器和终点监督的正式对照。默认只读，--apply 按各自评分登记 last 入口。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import archive_process_images as images
from scripts import organize_artifacts as layout

NODE = layout.node_folder("N21")
ARMS = ("constant_lr", "incremental", "velocity_residual")
SEEDS = (17, 29, 43)
REPORT = "三种子解码器与冻结基线比较.json"
SCORES = "评分产物与哈希.json"
INDEX = "解码器训练与独立比较证据索引.json"
ENDPOINT_REPORT = "终点监督三种子替换判定.json"
ENDPOINT_SCORES = "终点监督评分产物与哈希.json"
ENDPOINT_INDEX = "终点监督训练与独立比较证据索引.json"
ENDPOINT = "endpoint_supervision"
TARGET = "target_frame_residual"
TARGET_REPORT = "目标行进坐标残差三种子五条件比较.json"
TARGET_SCORES = "目标坐标评分产物与哈希.json"
TARGET_INDEX = "目标行进坐标训练与独立比较证据索引.json"
SELECTOR_INDEX = "固定选模与方向诊断交付索引.json"
SELECTOR = "n21_selector_diagnostics_9110e919bdc0856c"
SELECTOR_DIGEST = "55b2bc7ee204781f8c8070749300075b8ff6e2ebce7a4708deecab733abbe5a6"
RECEIPT = "解码器对照硬盘归档核验.json"
SEED_FILES = ("best.pt", "latest.pt", "validation_predictions.npz", "result.json", "per_agent_metrics.csv",
              "step_metrics.csv", "epoch_metrics.csv")


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def checked_files(directory, name):
    files = layout.read(directory / name)
    require(isinstance(files, dict) and files, f"产物清单为空：{directory / name}")
    for path, expected in files.items():
        source = layout.bounded(directory, path)
        require(layout.sha(source) == expected, f"原件与清单 SHA 不符：{source}")
    return files


def evidence(root, file):
    return {"path": file.relative_to(root).as_posix(), "sha256": layout.sha(file), "bytes": file.stat().st_size}


def study_index(run):
    if run.name.startswith("n21_selector_review_"):
        return SELECTOR_INDEX
    if run.name.startswith("n21_target_frame_trial_"):
        return TARGET_INDEX
    return ENDPOINT_INDEX if run.name.startswith("n21_endpoint_trial_") else INDEX


def check_selector(root, path):
    require(path == root / NODE / "04_开发与复核" / SELECTOR and
            layout.sha(path / "诊断证据与哈希.json") == SELECTOR_DIGEST, "缺本次恒速选模及方向诊断的封存清单")
    index = layout.read(path / "诊断证据与哈希.json")
    require(index["status"] == "verified" and index["source_validation_rows"] == 35424, "固定选模分母与原件不同")
    for name, digest in index["files"].items():
        require(layout.sha(layout.bounded(path, name)) == digest, f"固定选模诊断原件改变：{name}")


def transfer_evidence(root, directory):
    directory = (root / directory).resolve()
    require(directory.parent == root / NODE / "03_验收证据" and
            re.fullmatch(r"n21_transfer_selection_[0-9a-f]{32}", directory.name),
            "须使用本次三种子双模型选模的独立评分目录")
    manifest = "双模型选模产物与哈希.json"
    files = checked_files(directory, manifest)
    report_name, seal = "双模型轨迹选模开发结果.json", "三种子选择封存与输入哈希.json"
    require({report_name, seal, "三种子逐目标单条误差与配对变化.csv", "图表来源与哈希.json"} <= files.keys()
            and sum(name.endswith(".npz") for name in files) == 3, "双模型选模缺少评分、三份预封存选择或原始表")
    report = layout.read(directory / report_name)
    require(report["status"] == "verified" and report["domain"] == "TFD model_val"
            and files[seal] == report["selection_seal_sha256"], "双模型选模未绑定评分前的三份原始选择")
    frozen = layout.read(directory / seal)
    require(frozen["status"] == "frozen_before_future" and [(s["seed"],s["targets"]) for s in frozen["sets"]] ==
            [(s,11808) for s in SEEDS], "双模型评分前封存种子或目标数不同")
    originals = {}
    for record in frozen["sets"]:
        require(files[record["file"]] == record["sha256"] and set(record["sources"]) == {ENDPOINT, "velocity_residual"},
                "双模型用于评分的选择或模型来源不同")
        for model, artifacts in record["sources"].items():
            require({Path(name).name for name in artifacts} ==
                    {"best.pt", "validation_predictions.npz", "manifest.json", "evidence_index.json"},
                    "双模型封存来源缺少训练索引、配方、权重或预测")
            for name, digest in artifacts.items():
                path = Path(name)
                require("artifacts" in path.parts, "封存的原模型来源缺少硬盘项目位置")
                rel = Path(*path.parts[path.parts.index("artifacts")+1:])
                require(rel.is_relative_to(NODE / "02_运行产物") and
                        any(re.fullmatch(rf"n21_rc_comparison_{model}_train_[0-9a-f]{{32}}", p) for p in rel.parts),
                        "双模型封存来源不在该模型的训练产物目录")
                if path.name in ("best.pt", "validation_predictions.npz"):
                    require(path.parent.name == f"seed_{record['seed']}", "双模型权重和预测跨种子")
                require(rel not in originals or originals[rel] == digest, "同一训练来源哈希冲突")
                originals[rel] = digest
    for path, digest in originals.items():
        require(layout.sha(layout.bounded(root, path)) == digest, f"双模型预测或权重不再匹配：{path}")
    for rule in ("nearest_velocity_top1", ENDPOINT, "velocity_residual"):
        measured = report["summary"]["overall"][rule]
        require(measured["target_seed_pairs"] == 35424 and
                [(r["seed"],r["targets"]) for r in measured["per_seed"]] == [(s,11808) for s in SEEDS],
                "双模型选模三种子或验证分母不符")
    require([(r["seed"], r["identical_targets"]) for r in report["unchanged_oracle"]] == [(s,11808) for s in SEEDS],
            "双模型选模改变了实测六选一候选结果")
    decision = report["decision"]
    new, old = (report["summary"]["overall"][key] for key in ("nearest_velocity_top1", ENDPOINT))
    checks = {"lower_FDE": new["FDE_m"] < old["FDE_m"], "lower_miss": new["misses"] < old["misses"],
              "nonincreasing_ADE": new["ADE_m"] <= old["ADE_m"]}
    require(decision["checks"] == checks and decision["additional_single_trajectory_candidate"] is all(checks.values()),
            "双模型单条候选的判定与已登记三条件不符")
    return directory, {"score_index": evidence(root, directory / manifest), "selection_seal": evidence(root,directory / seal),
                       "decision": decision, "unchanged_oracle": report["unchanged_oracle"]}


def regression_outputs(root, regression):
    path = regression / "回归新增物理目录.json"
    if not path.exists():
        return [], {}
    folders = layout.read(path)["paths"]
    require(isinstance(folders, list) and len(folders) == len(set(folders)), "回归新增目录清单重复或类型不符")
    approved = {layout.node_folder("N11") / "04_开发与复核/n11_pipeline_checks": r"[0-9a-f]{32}",
                layout.node_folder("N17") / "04_开发与复核/本机入口机制图": r"unit_[0-9a-f]{32}"}
    items, counts = [], {}
    for name in sorted(folders):
        rel = Path(name)
        require(rel.parent in approved and re.fullmatch(approved[rel.parent], rel.name),
                f"回归产物须为本次 N11 或 N17 的单个机制运行：{name}")
        folder = layout.bounded(root, rel)
        require(folder == (root / rel).resolve() and folder.is_dir() and folder.resolve() == folder,
                "回归目录跨过真实物理路径")
        files = sorted(f for f in folder.rglob("*") if f.is_file())
        require(files and all(f == f.resolve() for f in files), "回归机制运行中缺原件或存在链接")
        items.extend(evidence(root, f) for f in files)
        pictures = list(images.artifact_images(root, rel))
        require(all(re.search(r"[\u4e00-\u9fff]", p.stem) for p in pictures), "回归机制图未使用中文名")
        counts[rel.as_posix()] = len(pictures)
    return items, counts


def transfer_inference_evidence(root, directory, selection):
    directory = (root / directory).resolve()
    require(directory.parent == root / NODE / "03_验收证据" and
            re.fullmatch(r"n21_transfer_inference_[0-9a-f]{32}", directory.name),
            "双模型时延须来自独立实物运行")
    manifest = "双模型推理产物与哈希.json"
    main = "双模型离线推理与回放核验.json"
    files = checked_files(directory, manifest)
    require(main in files and any(name.endswith(".csv") for name in files), "双模型回放缺少回执或逐次真实原值")
    measured = layout.read(directory / main)
    require((measured["status"], measured["warmup"], measured["measured_per_config"]) == ("verified", 20, 200) and
            [r["seed"] for r in measured["rows"]] == list(SEEDS), "双模型三种子实际回放与计时尚未全部核验")
    frozen = layout.read(root / selection["selection_seal"]["path"])["sets"]
    for record, row in zip(frozen, measured["rows"], strict=True):
        hashes = {arm: next(d for name,d in assets.items() if Path(name).name == "best.pt")
                  for arm,assets in record["sources"].items()}
        require(row["checkpoints"] == hashes and row["status"] == "verified" and row["batch1_replay"] and
                row["original_batch_replay"] and 0 < row["p50_ms"] <= row["p95_ms"] <= row["max_ms"],
                "双模型时延权重、实际两批次回放或时间量值不符")
    return directory, {"index": evidence(root, directory / manifest), "receipt": evidence(root, directory / main),
                       "rows": measured["rows"], "warmup": measured["warmup"], "measured_per_config": measured["measured_per_config"]}


def selector_review(root, regression, transfer=None, hardware=None):
    """交付已实测的无训练诊断与全仓回归。生成的索引独立于任何新训练的结果。"""
    directory = root / NODE / "03_验收证据"
    regression = (root / regression).resolve()
    require(regression.parent == directory and regression.is_dir() and not layout.is_link(regression),
            "全仓回归须位于本节点独立03证据目录")
    diagnostic = root / NODE / "04_开发与复核" / SELECTOR
    check_selector(root, diagnostic)
    logs = sorted(regression.glob("*.log"))
    outcomes = {}
    for log in logs:
        tail = log.read_text(encoding="utf-8-sig").strip().splitlines()[-4:]
        if tail and tail[-1] == "OK":
            for line in tail[:-1]:
                count = re.fullmatch(r"Ran (\d+) tests in [\d.]+s", line.strip())
                if count:
                    outcomes[log.name] = int(count.group(1))
    require("全仓单元测试.log" in outcomes and outcomes["全仓单元测试.log"] > 0,
            "缺明确通过且无跳过的全仓单元测试日志")
    identity = [SELECTOR_DIGEST, layout.sha(regression / "全仓单元测试.log")]
    regression_files, regression_counts = regression_outputs(root, regression)
    if (regression / "回归新增物理目录.json").is_file():
        identity.append(layout.sha(regression / "回归新增物理目录.json"))
    sources = [diagnostic, regression]
    transfer_summary = hardware_result = None
    if transfer is not None:
        folder, transfer_summary = transfer_evidence(root, transfer)
        sources.append(folder)
        identity.append(transfer_summary["score_index"]["sha256"])
    if hardware is not None:
        require(transfer_summary is not None, "双模型硬件测量须绑定已经封存的双模型选模对照")
        folder, hardware_result = transfer_inference_evidence(root, hardware, transfer_summary)
        sources.append(folder)
        identity.append(hardware_result["index"]["sha256"])
    run = directory / ("n21_selector_review_" + hashlib.sha256("\n".join(identity).encode("ascii")).hexdigest()[:32])
    extra, counts = supplementary(root, sources, set())
    return run, {"node": "N21", "run_id": run.name, "role": "TFD train/model_val 离线开发诊断",
                 "training_updates": 0, "offline_selection_forward_passes": 0, "existing_seed_predictions": list(SEEDS),
                 "validated_targets_per_seed": 11808, "target_seed_pairs": 35424, "regression_tests": outcomes,
                 "diagnostic_index": evidence(root, diagnostic / "诊断证据与哈希.json"), "transfer_comparison": transfer_summary,
                 "separate_hardware_replay": hardware_result,
                 "figure_counts": {**counts, **regression_counts}, "supplementary_files": extra + regression_files}


def target_frame_training(root, report, supplements):
    require(report["status"] == "verified" and report["role"] == "TFD model_val" and
            report["horizons_s"] == [1, 2, 3, 5] and report["miss_threshold_m_strictly_greater"] == 2.,
            "目标行进坐标评分的角色、时域或漏预测阈值不符")
    new = report["summary"][TARGET]["5s"]
    old = report["summary"][ENDPOINT]["5s"]
    groups = {k for k in new if k.startswith("physical:")}
    require(len(groups) == 7 and new.keys() == old.keys() and
            sum(new[k]["targets_per_seed"] for k in groups) == 11808,
            "目标坐标五秒评分缺物理组或完整目标")
    new_overall, old_overall = new["overall"], old["overall"]
    for row in (new_overall, old_overall):
        require((row["targets_per_seed"], row["target_seed_pairs"]) == (11808, 35424),
                "目标坐标同目标分母不符")
    checks = {"oracle_5s_miss_strictly_lower": new_overall["oracle_misses"] < old_overall["oracle_misses"],
              "minADE_not_higher": new_overall["minADE_m"]["mean"] <= old_overall["minADE_m"]["mean"],
              "minFDE_not_higher": new_overall["minFDE_m"]["mean"] <= old_overall["minFDE_m"]["mean"],
              "top1_FDE_not_higher": new_overall["FDE_m"]["mean"] <= old_overall["FDE_m"]["mean"],
              "top1_5s_miss_not_higher": new_overall["top1_misses"] <= old_overall["top1_misses"]}
    require(report["decision"] == {"checks": checks, "replace_endpoint_supervision_for_TFD_development": all(checks.values())},
            "目标坐标五条件判定与两组实际分数不同")
    source = {Path(key): digest for key, digest in report["score_sources"].items()}
    indexes = [p for p in source if p.name == "evidence_index.json" and
               re.fullmatch(r"n21_rc_comparison_target_frame_residual_train_[0-9a-f]{32}",p.parent.name)]
    require(len(indexes) == 1, "目标行进坐标的评分来源须对应唯一训练运行")
    frozen = indexes[0]
    train = root / NODE / "02_运行产物" / frozen.parent.name
    meta_hash = layout.read(train / "evidence_index.json")["manifest.json"]
    require([a["seed"] for a in report["training"]] == list(SEEDS), "新配方训练种子不完整")
    rows = []
    for audit in report["training"]:
        seed = audit["seed"]
        folder = frozen.parent / f"seed_{seed}"
        hashes = {**audit["sha256"], "per_agent_metrics.csv": source[folder / "per_agent_metrics.csv"]}
        for name in ("result.json", "best.pt", "validation_predictions.npz"):
            require(hashes[name] == source[folder / name], f"独立评分和训练核验的原件有差异：{seed}/{name}")
        rows.append({"directory": str(folder), "arm": TARGET, "seed": seed, "source_sha256": hashes,
                     "run_index_sha256": source[frozen], "run_manifest_sha256": meta_hash})

    diagnostic = [p for p in supplements if p.name == SELECTOR]
    require(len(diagnostic) == 1, "缺本次恒速选模与方向诊断")
    check_selector(root, diagnostic[0])
    latency = [p for p in supplements if re.fullmatch(r"n21_target_frame_latency_[0-9a-f]{32}", p.name)]
    require(len(latency) == 1 and latency[0].parent == root / NODE / "03_验收证据", "须指明本次独立权重重放与时延目录")
    timing_files = checked_files(latency[0], "计时产物与哈希.json")
    timing_name = "候选解码器时延与重放核验.json"
    require(timing_name in timing_files, "缺独立权重时延结果")
    timing = layout.read(latency[0] / timing_name)
    require((timing["status"], timing["passed"], timing["failed"], timing["batch"], timing["warmup"],
             timing["measured_per_config"]) == ("verified", 3, 0, 1, 20, 200) and
            timing["raw_times_sha256"] == timing_files["逐次同步预测耗时.csv"], "时延未完成三种子的冻结协议")
    for measured, row in zip(timing["rows"], rows, strict=True):
        require(measured["arm"] == TARGET and measured["seed"] == row["seed"] and
                measured["status"] == measured["batch1_status"] == measured["original_batch_status"] == "verified" and
                measured["checkpoint_sha256"] == row["source_sha256"]["best.pt"] and
                measured["predictions_sha256"] == row["source_sha256"]["validation_predictions.npz"] and
                measured["run_manifest_sha256"] == meta_hash and measured["run_index_sha256"] == source[frozen],
                "实测时延或批量回放未引用同种子的实际权重与预测")
    return rows


def endpoint_evidence(root, report, supplements):
    require(report["status"] == "verified" and report["domain"] == "TFD model_val" and
            report["seeds"] == list(SEEDS) and (report["unique_targets"], report["target_seed_pairs"]) ==
            (11808, 35424), "终点监督的三种子、独立目标或配对分母不符")
    checks = report["decision"]["checks"]
    new = report["summary"][ENDPOINT]["overall"]
    old = report["summary"]["velocity_residual"]["overall"]
    expected = {"lower_5s_MissRate": new["MissRate"]["mean"] < old["MissRate"]["mean"],
                "nonincreasing_minADE": new["minADE_m"]["mean"] <= old["minADE_m"]["mean"],
                "nonincreasing_minFDE": new["minFDE_m"]["mean"] <= old["minFDE_m"]["mean"]}
    require(checks == expected and report["decision"]["replace_velocity_residual_for_TFD_development"]
            is all(expected.values()), "终点监督替换判定与三种子实测均值不符")
    records = report["runs"][ENDPOINT]
    audit = report["training"]
    require([r["seed"] for r in audit] == [r["seed"] for r in records] == list(SEEDS), "缺终点监督的训练核验")
    source = {Path(p).as_posix(): digest for p, digest in report["score_sources"].items()}
    rows = []
    for row, checked in zip(records, audit, strict=True):
        original = Path(row["directory"])
        name = original.parent.name
        require(re.fullmatch(r"n21_rc_comparison_endpoint_supervision_train_[0-9a-f]{32}", name),
                "终点监督权重路径不符")
        run = root / NODE / "02_运行产物" / name
        hashes = {**checked["sha256"], "per_agent_metrics.csv": source[(original / "per_agent_metrics.csv").as_posix()]}
        require(all(source[(original / f).as_posix()] == hashes[f] for f in
                    ("result.json", "validation_predictions.npz", "best.pt")), "终点监督评分与训练原件不同")
        rows.append({**row, "source_sha256": hashes,
                     "run_index_sha256": source[(original.parent / "evidence_index.json").as_posix()],
                     "run_manifest_sha256": layout.read(run / "evidence_index.json")["manifest.json"]})
    diagnostics = [p for p in supplements if re.fullmatch(r"n21_endpoint_misses_[0-9a-f]{32}", p.name)]
    require(len(diagnostics) == 1 and diagnostics[0].parent == root / NODE / "03_验收证据",
            "终点监督须用 --supplement 指定含本次候选的独立漏预测诊断目录")
    diagnostic = diagnostics[0]
    files = checked_files(diagnostic, "诊断产物与哈希.json")
    diag_report = "分时域与五秒终点漏预测诊断.json"
    require({diag_report, "逐目标各时域终点与方向原值.csv", "五秒长尾轨迹与六模式原值.json", "图表来源与哈希.json"}
            <= files.keys(), "漏预测诊断缺原值、案例或图表来源")
    detail = layout.read(diagnostic / diag_report)
    candidates = detail["per_seed"].get(Path(rows[0]["directory"]).parent.name, [])
    require(detail["status"] == "verified" and detail["validation_targets"] == 11808 and
            [r["seed"] for r in candidates] == list(SEEDS), "诊断缺本次终点监督的三个种子")
    for row, alternate in zip(rows, candidates, strict=True):
        require(all(row["source_sha256"][f] == alternate["source_sha256"][f] for f in
                    ("result.json", "validation_predictions.npz", "per_agent_metrics.csv", "best.pt")),
                "漏预测诊断与替换判定引用的实物不同")
    return rows


def inspect(root, run, supplements=()):
    root = Path(root).resolve()
    evidence_root = root / NODE / "03_验收证据"
    run = (evidence_root / run).resolve()
    require(run.parent == evidence_root and re.fullmatch(r"n21_(decoder_comparison|endpoint_trial|target_frame_trial)_[0-9a-f]{32}", run.name),
            "请选择 N21 验收证据下的解码器比较运行目录")
    endpoint = run.name.startswith("n21_endpoint_trial_")
    report_name = ENDPOINT_REPORT if endpoint else REPORT
    score_index = ENDPOINT_SCORES if endpoint else SCORES
    raw = {"逐目标三个模型五秒误差与漏预测.csv"} if endpoint else {"原序漏预测与最大退化案例.json", "全部验证目标逐模型同种子原值.csv"}
    target_frame = study_index(run) == TARGET_INDEX
    if target_frame:
        report_name, score_index, raw = TARGET_REPORT, TARGET_SCORES, {"两种坐标残差逐目标五秒误差.csv"}
    scores = checked_files(run, score_index)
    require({report_name, "图表来源与哈希.json", *raw} <= scores.keys(),
            "缺独立评分、案例、逐目标原值或图表来源")
    score_plots = layout.read(run / "图表来源与哈希.json")
    require(score_plots["outputs"] and score_plots["sources"] and
            all(scores.get(name) == digest for name, digest in score_plots["sources"].items()),
            "评分图集与原始比较数据不一致")
    result = layout.read(run / report_name)
    supplements = [(root / arg).resolve() for arg in supplements]
    if target_frame:
        training_rows = target_frame_training(root, result, supplements)
        arm_names = (TARGET,)
    elif endpoint:
        training_rows = endpoint_evidence(root, result, supplements)
        arm_names = (ENDPOINT,)
    else:
        require(result["status"] == "verified" and result["candidate_count"] == len(ARMS) and
                result["training_targets"] == 26413 and result["validation_targets"] == 11808 and
                result["physical_groups"] == 7, "尚未完整复算三臂同批目标")
        training_rows, arm_names = result["runs"], ARMS
    sources = {run}
    arms = {}
    for arm in arm_names:
        rows = sorted((r for r in training_rows if r["arm"] == arm), key=lambda r: r["seed"])
        require([r["seed"] for r in rows] == list(SEEDS), f"{arm} 种子有缺少或重复")
        # 评分记录的是运行时绝对路径；移动硬盘换盘符后仍在当前节点的真实目录查找。
        seeds = [Path(r["directory"].replace("\\", "/")) for r in rows]
        name = seeds[0].parent.name
        require(re.fullmatch(rf"n21_rc_comparison_{arm}_train_[0-9a-f]{{32}}", name), f"训练身份无效：{name}")
        train = root / NODE / "02_运行产物" / name
        require(train.resolve() == train, f"训练实物目录经过联接：{train}")
        idx = evidence(root, train / "evidence_index.json")
        files = checked_files(train, "evidence_index.json")
        state = layout.read(train / "status.json")
        require(state["run_id"] == name and state["status"] == "completed" and
                state["requested_seeds"] == list(SEEDS), f"训练未完成：{name}")
        require({"manifest.json", "status.json", "environment.json"} <= files.keys(), f"运行清单不完整：{name}")
        for path, row in zip(seeds, rows):
            seed = row["seed"]
            relative = (NODE / "02_运行产物" / name / f"seed_{seed}").parts
            require(path.parts[-len(relative):] == relative and idx["sha256"] == row["run_index_sha256"] and
                    files["manifest.json"] == row["run_manifest_sha256"], f"评分来源与训练目录身份不同：{arm}/{seed}")
            require(all(files[f"seed_{seed}/{f}"] == row["source_sha256"][f] for f in SEED_FILES),
                    f"权重、预测或训练记录与评分用原件不同：{arm}/{seed}")
            require(f"seed_{seed}/中文图集/训练图表来源与哈希.json" in files, f"训练图集未封存：{arm}/{seed}")
            gallery = layout.read(train / f"seed_{seed}" / "中文图集/训练图表来源与哈希.json")
            require(gallery["assets"] and gallery["sources"] == {f: row["source_sha256"][f] for f in
                    ("step_metrics.csv", "epoch_metrics.csv")}, f"训练图集与逐步、逐轮原值不同：{arm}/{seed}")
            seed_result = layout.read(train / f"seed_{seed}" / "result.json")
            require((seed_result["status"], seed_result["seed"], seed_result["steps"], seed_result["epochs"]) ==
                    ("completed", seed, 1239, 3) and seed_result["checkpoint_reload_equal"], f"未完成训练：{arm}/{seed}")
        sources.add(train)
        arms[arm] = {"seeds": list(SEEDS), "run_index": idx, "indexed_files": len(files)}
        if endpoint or target_frame:
            arms[arm]["decision"] = result["decision"]
            weights = []
            for row in rows:
                prefix = train.relative_to(root) / f"seed_{row['seed']}"
                saved = {"seed": row["seed"]}
                for filename in ("best.pt", "latest.pt"):
                    saved[filename] = {"path": (prefix / filename).as_posix(), "sha256": row["source_sha256"][filename]}
                weights.append(saved)
            arms[arm]["weights"] = weights
    extra, figure_counts = supplementary(root, supplements, sources)
    return run, {"node": "N21", "run_id": run.name, "role": "TFD model_val",
                 "training_arms": arms, "validated_targets_per_run": 11808, "physical_groups": 7,
                 "score_index": evidence(root, run / score_index), "figure_counts": figure_counts,
                 "supplementary_files": extra}


def supplementary(root, supplements, sources):
    extra = {}
    for arg in supplements:
        path = (root / arg).resolve()
        require(any(path.is_relative_to(root / NODE / bucket) for bucket in
                    ("02_运行产物", "03_验收证据", "04_开发与复核")), f"附加证据须在 N21 的原运行目录：{path}")
        require(path.exists() and not any(p.is_relative_to(path) or path.is_relative_to(p) for p in sources),
                f"附加证据不存在或与已收录目录重复：{path}")
        items = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        require(items, f"附加证据目录为空：{path}")
        for file in items:
            require(file.resolve() == file, f"附加证据越过实物目录：{file}")
            asset = evidence(root, file)
            extra[asset["path"]] = asset
        if path.is_dir() or path.suffix.lower() in images.EXTENSIONS:
            sources.add(path if path.is_dir() else path.parent)
    scopes = sorted(p.relative_to(root).as_posix() for p in sources)
    figure_counts = {}
    for scope in scopes:
        files = list(images.artifact_images(root, scope))
        for folder in sorted({p.parent for p in files}):
            provenance = images.image_provenance(folder, root)
            for img in (p for p in files if p.parent == folder):
                require(re.search(r"[\u4e00-\u9fff]", img.stem) and img.name in provenance and
                        layout.sha(img) == provenance[img.name][0], f"图片命名、来源或原件不符：{img}")
        figure_counts[scope] = len(files)
    return [extra[k] for k in sorted(extra)], figure_counts


def proposal(root, catalog, run, digest):
    alias = "last_" + run.name
    location = run.relative_to(root).as_posix()
    endpoint = run.name.startswith("n21_endpoint_trial_")
    purpose = "RC-STGT终点监督的三种子独立开发对照、替换判定与漏预测诊断" if endpoint else "RC-STGT三种解码与学习率配方的九次训练、独立评分与中文图集"
    if study_index(run) == TARGET_INDEX:
        purpose = "RC-STGT目标行进坐标的三种子训练、五条件判定、时延与方向诊断"
    elif study_index(run) == SELECTOR_INDEX:
        purpose = "TFD既有预测的单轨迹选择、方向分布与全仓回归"
    entry = dict(node="N21", purpose=purpose,
                 directory=(NODE / "01_最终结果" / alias).as_posix(), legacy_directory=alias,
                 original_artifact_path=location, physical_artifact_path=location,
                 evidence_file=study_index(run), evidence_sha256=digest)
    matches = [r for r in catalog["entries"] if r["directory"] == entry["directory"] or
               r.get("legacy_directory") == alias or r["original_artifact_path"] == location]
    if matches:
        require(matches == [entry], "既有 last 或来源登记的身份不同")
        return catalog, entry
    return {**catalog, "entries": [*catalog["entries"], entry]}, entry


def append_navigation(path, marker, line):
    raw = path.read_bytes() if path.exists() else b""
    section = (marker + "\n" + line + "\n").encode("utf-8")
    if marker.encode("utf-8") in raw:
        require(section in raw, f"导航已有同名但内容不同的章节：{path}")
    else:
        images.write_raw(path, raw + b"\n\n" + section)


def register(root, run, result):
    endpoint = run.name.startswith("n21_endpoint_trial_")
    index_file = run / study_index(run)
    if index_file.exists():
        require(layout.read(index_file) == result, "同名冻结索引内容不同，请核对附加证据")
    else:
        layout.write(index_file, result)
    catalog = layout.read(layout.CATALOG)
    updated, entry = proposal(root, catalog, run, layout.sha(index_file))
    plan = layout.build_plan(root, updated)
    require(not plan["moves"], "检测到无关的待迁移产物，请先核对")
    pointer = images.ARCHIVE_ROOT / "图片来源与哈希.json"
    before = images.load_catalog(root, pointer)
    if (run / RECEIPT).is_file():
        receipt = layout.read(run / RECEIPT)
        require(updated == catalog and receipt["entry"] == entry, "冻结回执与现行目录表不一致")
        for field in ("directory", "legacy_directory"):
            alias = root / entry[field]
            require(layout.is_link(alias) and os.path.samefile(alias, run), f"新登记的入口失效：{alias}")
        images.verify(root, before)
        return receipt
    stats = images.archive(root, images.ARCHIVE_ROOT, discover_under=list(result["figure_counts"]))
    current = images.load_catalog(root, pointer)
    table = {r["original_artifact_path"]: r for r in current["images"]}
    require(stats["moved"] == 0 and len(table) == stats["verified"] and
            all(table[r["original_artifact_path"]] == r for r in before["images"]), "旧图索引被改变或图片发生移动")
    for scope, count in result["figure_counts"].items():
        require(sum(path.startswith(scope + "/") for path in table) == count, f"图集登记与实物数不符：{scope}")
    registered = layout.apply_plan(plan, updated, run / "目录整理核验.json")
    require(registered == updated and layout.read(layout.CATALOG) == catalog, "旧目录表或已读版本发生变化")
    for r in registered["entries"]:
        target = root / r["physical_artifact_path"]
        for field in ("directory", "legacy_directory"):
            alias = root / r[field]
            require(layout.is_link(alias) and os.path.samefile(alias, target) and
                    layout.sha(alias / r["evidence_file"]) == r["evidence_sha256"], f"已有入口失效：{alias}")
    if registered != catalog:
        layout.write(layout.CATALOG, registered)
    alias = entry["legacy_directory"]
    marker = f"<!-- {alias} -->"
    relative = entry["directory"]
    if endpoint or index_file.name in (TARGET_INDEX, SELECTOR_INDEX):
        text = {TARGET_INDEX: "目标行进坐标的三种子训练、五项指标与方向诊断",
                SELECTOR_INDEX: "冻结预测的单轨迹选择、候选方向分布与全仓回归",
                ENDPOINT_INDEX: "终点监督的三个种子、替换判定与漏预测诊断"}[index_file.name]
        append_navigation(root / NODE / "目录说明.md", marker, f"RC-STGT 的[{text}](01_最终结果/{alias}/{index_file.name})。")
        append_navigation(root / "产物导航.md", marker, f"N21 的[{text}]({relative}/{index_file.name})。")
        append_navigation(root.parent / "数据集说明.md", marker, f"TFD 模型验证集的[{text}](artifacts/{relative}/{index_file.name})。")
    else:
        append_navigation(root / NODE / "目录说明.md", marker, f"RC-STGT 的[三种配方、九次训练及独立评分](01_最终结果/{alias}/{INDEX})。")
        append_navigation(root / "产物导航.md", marker, f"N21 的[解码器对照、预测原值与中文图集]({relative}/{INDEX})。")
        append_navigation(root.parent / "数据集说明.md", marker, f"TFD 三种解码配方的[同目标验证及权重索引](artifacts/{relative}/{INDEX})。")
    receipt = {"entry": entry, "active_entries": len(registered["entries"]),
               "retired_entries": len(registered["retired_entries"]), "verified_links": 2 * len(registered["entries"]),
               "suite_images": sum(result["figure_counts"].values()), "catalog_images": stats["verified"],
               "full_image_catalog": layout.read(pointer)["full_catalog"], "moved": 0}
    layout.write(run / RECEIPT, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT",
                        "H:/OccluActiSafeDataset")) / "artifacts")
    parser.add_argument("--comparison", type=Path, help="评分运行 ID 或实际绝对路径")
    parser.add_argument("--selector-regression", type=Path, help="仅归档原有权重的选模诊断和指定的本轮全仓回归证据")
    parser.add_argument("--transfer-selection", type=Path, help="与无训练诊断同交付的独立双模型选模评分目录")
    parser.add_argument("--transfer-inference", type=Path, help="双模型训练权重的独立本机回放与同步计时")
    parser.add_argument("--supplement", action="append", type=Path, default=[], help="附加实测回执的硬盘绝对路径或 artifacts 相对路径")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    root = args.artifacts_root.resolve()
    if args.selector_regression:
        require(not args.comparison and not args.supplement, "独立无训练交付只接收回归目录")
        run, result = selector_review(root, args.selector_regression, args.transfer_selection, args.transfer_inference)
        print(json.dumps(register(root, run, result) if args.apply else result, ensure_ascii=False, indent=2))
        return
    require(args.transfer_selection is None and args.transfer_inference is None, "双模型证据需要 --selector-regression")
    if args.comparison is None:
        require(not args.apply, "登记时请选定 --comparison")
        location = root / NODE / "03_验收证据"
        require(location.is_dir(), f"N21 硬盘证据目录不可用：{location}")
        candidates = [*location.glob("n21_decoder_comparison_*/" + SCORES),
                      *location.glob("n21_endpoint_trial_*/" + ENDPOINT_SCORES),
                      *location.glob("n21_target_frame_trial_*/" + TARGET_SCORES)]
        print(json.dumps([p.parent.name for p in sorted(candidates)],
                         ensure_ascii=False))
        return
    run, result = inspect(root, args.comparison, args.supplement)
    print(json.dumps(register(root, run, result) if args.apply else result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
