"""核验九次解码对照或三次终点监督对照。默认只读，--apply 按各自评分运行分别登记 last 入口。"""
import argparse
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
    require(run.parent == evidence_root and re.fullmatch(r"n21_(decoder_comparison|endpoint_trial)_[0-9a-f]{32}", run.name),
            "请选择 N21 验收证据下的解码器比较运行目录")
    endpoint = run.name.startswith("n21_endpoint_trial_")
    report_name = ENDPOINT_REPORT if endpoint else REPORT
    score_index = ENDPOINT_SCORES if endpoint else SCORES
    raw = {"逐目标三个模型五秒误差与漏预测.csv"} if endpoint else {"原序漏预测与最大退化案例.json", "全部验证目标逐模型同种子原值.csv"}
    scores = checked_files(run, score_index)
    require({report_name, "图表来源与哈希.json", *raw} <= scores.keys(),
            "缺独立评分、案例、逐目标原值或图表来源")
    score_plots = layout.read(run / "图表来源与哈希.json")
    require(score_plots["outputs"] and score_plots["sources"] and
            all(scores.get(name) == digest for name, digest in score_plots["sources"].items()),
            "评分图集与原始比较数据不一致")
    result = layout.read(run / report_name)
    supplements = [(root / arg).resolve() for arg in supplements]
    if endpoint:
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
        if endpoint:
            arms[arm]["decision"] = result["decision"]
            weights = []
            for row in rows:
                prefix = train.relative_to(root) / f"seed_{row['seed']}"
                saved = {"seed": row["seed"]}
                for filename in ("best.pt", "latest.pt"):
                    saved[filename] = {"path": (prefix / filename).as_posix(), "sha256": row["source_sha256"][filename]}
                weights.append(saved)
            arms[arm]["weights"] = weights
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
    return run, {"node": "N21", "run_id": run.name, "role": "TFD model_val",
                 "training_arms": arms, "validated_targets_per_run": 11808, "physical_groups": 7,
                 "score_index": evidence(root, run / score_index), "figure_counts": figure_counts,
                 "supplementary_files": [extra[k] for k in sorted(extra)]}


def proposal(root, catalog, run, digest):
    alias = "last_" + run.name
    location = run.relative_to(root).as_posix()
    endpoint = run.name.startswith("n21_endpoint_trial_")
    purpose = "RC-STGT终点监督的三种子独立开发对照、替换判定与漏预测诊断" if endpoint else "RC-STGT三种解码与学习率配方的九次训练、独立评分与中文图集"
    entry = dict(node="N21", purpose=purpose,
                 directory=(NODE / "01_最终结果" / alias).as_posix(), legacy_directory=alias,
                 original_artifact_path=location, physical_artifact_path=location,
                 evidence_file=ENDPOINT_INDEX if endpoint else INDEX, evidence_sha256=digest)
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
    index_file = run / (ENDPOINT_INDEX if endpoint else INDEX)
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
    if endpoint:
        text = "终点监督的三个种子、替换判定与漏预测诊断"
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
    parser.add_argument("--supplement", action="append", type=Path, default=[], help="附加实测回执的硬盘绝对路径或 artifacts 相对路径")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    root = args.artifacts_root.resolve()
    if args.comparison is None:
        require(not args.apply, "登记时请选定 --comparison")
        location = root / NODE / "03_验收证据"
        require(location.is_dir(), f"N21 硬盘证据目录不可用：{location}")
        candidates = [*location.glob("n21_decoder_comparison_*/" + SCORES),
                      *location.glob("n21_endpoint_trial_*/" + ENDPOINT_SCORES)]
        print(json.dumps([p.parent.name for p in sorted(candidates)],
                         ensure_ascii=False))
        return
    run, result = inspect(root, args.comparison, args.supplement)
    print(json.dumps(register(root, run, result) if args.apply else result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
