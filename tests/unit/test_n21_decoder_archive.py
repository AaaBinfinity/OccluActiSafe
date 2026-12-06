"""N21 解码器最终归档的完成门槛、图源、旧入口与重试。"""
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import archive_n21_decoder_comparison as archive


class DecoderArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.root = base / "disk/artifacts"
        self.workspace = base / "repo"
        self.node = self.root / archive.NODE
        self.run = self.node / "03_验收证据" / ("n21_decoder_comparison_" + "f" * 32)
        self.runs = {}
        self.rows = []
        for i, arm in enumerate(archive.ARMS):
            train = self.node / "02_运行产物" / (f"n21_rc_comparison_{arm}_train_" + str(i) * 32)
            self.runs[arm] = train
            for file, contents in (("manifest.json", {"arm": arm}), ("environment.json", {"tests": True}),
                                   ("status.json", {"status": "completed", "run_id": train.name,
                                                    "requested_seeds": list(archive.SEEDS)})):
                archive.layout.write(train / file, contents)
            records = []
            for seed in archive.SEEDS:
                d = train / f"seed_{seed}"
                d.mkdir()
                for name in archive.SEED_FILES:
                    (d / name).write_bytes(name.encode())
                archive.layout.write(d / "result.json", {"status": "completed", "seed": seed, "epochs": 3,
                                                        "steps": 1239, "checkpoint_reload_equal": True})
                gallery = d / "中文图集"
                gallery.mkdir()
                img = gallery / "训练误差.png"
                img.write_bytes(b"unit image")
                archive.layout.write(gallery / "训练图表来源与哈希.json", {
                    "assets": [{"path": img.name, "sha256": archive.layout.sha(img)}],
                    "sources": {f: archive.layout.sha(d / f) for f in ("epoch_metrics.csv", "step_metrics.csv")}})
                records.append({"seed": seed, "directory": str(d), "arm": arm,
                                "source_sha256": {f: archive.layout.sha(d / f) for f in archive.SEED_FILES}})
            index = self.index_files(train, "evidence_index.json")
            self.rows.extend(dict(r, run_index_sha256=archive.layout.sha(index),
                                  run_manifest_sha256=archive.layout.sha(train / "manifest.json")) for r in records)
        self.run.mkdir(parents=True)
        self.report = {"status": "verified", "training_targets": 26413, "validation_targets": 11808,
                       "physical_groups": 7, "candidate_count": 3, "runs": self.rows}
        for f in ("原序漏预测与最大退化案例.json", "全部验证目标逐模型同种子原值.csv", "同目标误差.png"):
            (self.run / f).write_bytes(b"mechanism fixture")
        self.freeze_score()

    def index_files(self, folder, name):
        output = folder / name
        archive.layout.write(output, {f.relative_to(folder).as_posix(): archive.layout.sha(f)
                                      for f in sorted(folder.rglob("*")) if f.is_file() and f != output})
        return output

    def freeze_score(self):
        archive.layout.write(self.run / archive.REPORT, self.report)
        archive.layout.write(self.run / "图表来源与哈希.json", {
            "sources": {archive.REPORT: archive.layout.sha(self.run / archive.REPORT)},
            "outputs": [{"file": "同目标误差.png", "sha256": archive.layout.sha(self.run / "同目标误差.png")}]})
        self.index_files(self.run, archive.SCORES)

    def test_preview_and_missing_or_duplicate_seed(self):
        extra = self.node / "04_开发与复核/专项复核/实测结果.log"
        extra.parent.mkdir(parents=True)
        extra.write_bytes(b"mechanism proof")
        _, result = archive.inspect(self.root, self.run.name, [extra])
        self.assertEqual(10, sum(result["figure_counts"].values()))
        self.assertEqual(result["supplementary_files"], [archive.evidence(self.root, extra)])
        self.assertFalse((self.run / archive.INDEX).exists())
        self.rows[-1] = self.rows[-2]
        self.freeze_score()
        with self.assertRaisesRegex(ValueError, "种子"):
            archive.inspect(self.root, self.run)

    def test_edited_weight_and_detached_score_source(self):
        weight = self.runs["incremental"] / "seed_29/best.pt"
        weight.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "SHA"):
            archive.inspect(self.root, self.run)
        weight.write_bytes(b"best.pt")
        self.rows[-1]["run_index_sha256"] = "b" * 64
        self.freeze_score()
        with self.assertRaisesRegex(ValueError, "身份不同"):
            archive.inspect(self.root, self.run)

    def test_invalid_gallery_and_supplement(self):
        with self.assertRaisesRegex(ValueError, "附加证据"):
            archive.inspect(self.root, self.run, [self.run.parent])
        (self.run / "新误差图.svg").write_bytes(b"no source")
        with self.assertRaisesRegex(ValueError, "来源"):
            archive.inspect(self.root, self.run)

    def endpoint_fixture(self):
        trial = self.node / "02_运行产物" / ("n21_rc_comparison_endpoint_supervision_train_" + "c" * 32)
        shutil.copytree(self.runs["velocity_residual"], trial)
        archive.layout.write(trial / "status.json", {"status": "completed", "run_id": trial.name,
                                                  "requested_seeds": list(archive.SEEDS)})
        evidence_index = self.index_files(trial, "evidence_index.json")
        sources = {str(evidence_index): archive.layout.sha(evidence_index)}
        records, training, diagnostic_rows = [], [], []
        for seed in archive.SEEDS:
            path = trial / f"seed_{seed}"
            records.append({"arm": archive.ENDPOINT, "seed": seed, "directory": str(path)})
            hashes = {f: archive.layout.sha(path / f) for f in archive.SEED_FILES}
            training.append({"seed": seed, "sha256": {k: v for k, v in hashes.items() if k != "per_agent_metrics.csv"}})
            diagnostic_rows.append({"seed": seed, "source_sha256": hashes.copy()})
            sources.update({str(path / f): hashes[f] for f in ("result.json", "best.pt", "validation_predictions.npz",
                                                              "per_agent_metrics.csv")})
        run = self.node / "03_验收证据" / ("n21_endpoint_trial_" + "c" * 32)
        run.mkdir()
        report = run / archive.ENDPOINT_REPORT
        metrics = {"overall": {m: {"mean": 1.0} for m in ("MissRate", "minADE_m", "minFDE_m")}}
        archive.layout.write(report, {"domain": "TFD model_val", "status": "verified", "unique_targets": 11808,
                                      "target_seed_pairs": 35424, "seeds": list(archive.SEEDS), "score_sources": sources,
                                      "runs": {archive.ENDPOINT: records}, "training": training,
                                      "summary": {archive.ENDPOINT: metrics, "velocity_residual": metrics},
                                      "decision": {"checks": {"lower_5s_MissRate": False, "nonincreasing_minADE": True,
                                                             "nonincreasing_minFDE": True},
                                                   "replace_velocity_residual_for_TFD_development": False}})
        (run / "逐目标三个模型五秒误差与漏预测.csv").write_bytes(b"raw")
        img = run / "终点监督误差图.png"
        img.write_bytes(b"unit")
        archive.layout.write(run / "图表来源与哈希.json", {"outputs": [{"file": img.name, "sha256": archive.layout.sha(img)}],
                                                        "sources": {report.name: archive.layout.sha(report)}})
        self.index_files(run, archive.ENDPOINT_SCORES)
        diag = self.node / "03_验收证据" / ("n21_endpoint_misses_" + "d" * 32)
        archive.layout.write(diag / "分时域与五秒终点漏预测诊断.json", {"status": "verified", "validation_targets": 11808,
                                                            "per_seed": {trial.name: diagnostic_rows}})
        for f in ("逐目标各时域终点与方向原值.csv", "五秒长尾轨迹与六模式原值.json"):
            (diag / f).write_bytes(b"raw")
        archive.layout.write(diag / "图表来源与哈希.json", {"outputs": []})
        self.index_files(diag, "诊断产物与哈希.json")
        return run, diag

    def test_endpoint_is_separate_and_preserves_negative_outcome_and_weights(self):
        endpoint, diag = self.endpoint_fixture()
        _, result = archive.inspect(self.root, endpoint, [diag])
        details = result["training_arms"][archive.ENDPOINT]
        self.assertIs(details["decision"]["replace_velocity_residual_for_TFD_development"], False)
        self.assertEqual(len(details["weights"]), 3)
        for row in details["weights"]:
            for name in ("best.pt", "latest.pt"):
                self.assertEqual(archive.layout.sha(self.root / row[name]["path"]), row[name]["sha256"])
        old, original = archive.proposal(self.root, {"entries": []}, self.run, "a" * 64)
        updated, new = archive.proposal(self.root, old, endpoint, "b" * 64)
        self.assertEqual(updated["entries"], [original, new])
        self.assertNotEqual(original["directory"], new["directory"])
        self.assertEqual(new["evidence_file"], archive.ENDPOINT_INDEX)

    def test_endpoint_requires_matching_diagnostic_and_seed_sources(self):
        endpoint, diag = self.endpoint_fixture()
        with self.assertRaisesRegex(ValueError, "独立漏预测诊断"):
            archive.inspect(self.root, endpoint)
        diagnostic = diag / "分时域与五秒终点漏预测诊断.json"
        data = archive.layout.read(diagnostic)
        next(iter(data["per_seed"].values()))[0]["source_sha256"]["best.pt"] = "a" * 64
        archive.layout.write(diagnostic, data)
        self.index_files(diag, "诊断产物与哈希.json")
        with self.assertRaisesRegex(ValueError, "实物不同"):
            archive.inspect(self.root, endpoint, [diag])

    @unittest.skipUnless(os.name == "nt", "Windows 实物联接")
    def test_temp_disk_register_twice_preserves_old_entries_images_and_navigation(self):
        previous = self.node / "03_验收证据/原结果"
        previous.mkdir()
        file = previous / "证据.json"
        archive.layout.write(file, {"old": True})
        old = dict(node="N21", purpose="原结果", original_artifact_path=previous.relative_to(self.root).as_posix(),
                   physical_artifact_path=previous.relative_to(self.root).as_posix(),
                   directory=(archive.NODE / "01_最终结果/last_original").as_posix(),
                   legacy_directory="last_original", evidence_file=file.name, evidence_sha256=archive.layout.sha(file))
        catalog = self.workspace / "docs/最终结果目录.json"
        metadata = self.workspace / "docs/过程图"
        raw = {"entries": [old], "retired_entries": [{"original": "已退出"}],
               "storage": "按节点和用途归类的真实目录；last联接集中在各节点01_最终结果，根目录旧路径为隐藏兼容链接"}
        archive.layout.write(catalog, raw)
        nav = self.root / "产物导航.md"
        nav.write_bytes("用户原有说明\r\n".encode())
        with ExitStack() as stack:
            for module, field, value in ((archive.images, "PROJECT_ROOT", self.workspace),
                                         (archive.images, "ARCHIVE_ROOT", metadata),
                                         (archive.layout, "CATALOG", catalog)):
                stack.enter_context(patch.object(module, field, value))
            archive.images.archive(self.root, metadata, discover_under=[archive.NODE / "03_验收证据/原结果"])
            run, result = archive.inspect(self.root, self.run)
            receipt = archive.register(self.root, run, result)
            actual = archive.layout.read(catalog)
            self.assertEqual(actual["entries"][:-1], raw["entries"])
            self.assertEqual(actual["retired_entries"], raw["retired_entries"])
            self.assertEqual((receipt["verified_links"], receipt["suite_images"]), (4, 10))
            self.assertTrue(nav.read_text(encoding="utf-8").startswith("用户原有说明\n"))
            before = (nav.read_bytes(), (run / archive.RECEIPT).read_bytes(), catalog.read_bytes())
            self.assertEqual(archive.register(self.root, run, result), receipt)
            self.assertEqual(before, (nav.read_bytes(), (run / archive.RECEIPT).read_bytes(), catalog.read_bytes()))
            for entry in actual["entries"]:
                for key in ("directory", "legacy_directory"):
                    self.assertTrue(os.path.samefile(self.root / entry[key], self.root / entry["physical_artifact_path"]))


if __name__ == "__main__":
    unittest.main()
