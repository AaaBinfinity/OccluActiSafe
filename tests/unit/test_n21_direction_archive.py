"""以可复核的无训练交付和独立训练/计时权重身份覆盖 N21 两种结论。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import archive_n21_decoder_comparison as archive


class DirectionArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "artifacts"
        self.node = self.root / archive.NODE
        self.diagnostic = self.node / "04_开发与复核" / archive.SELECTOR
        self.diagnostic.mkdir(parents=True)
        source = self.diagnostic / "诊断原值.csv"
        source.write_bytes(b"test fixture")
        index = self.diagnostic / "诊断证据与哈希.json"
        archive.layout.write(index, {"status": "verified", "source_validation_rows": 35424,
                                     "files": {source.name: archive.layout.sha(source)}})
        digest = patch.object(archive, "SELECTOR_DIGEST", archive.layout.sha(index))
        digest.start()
        self.addCleanup(digest.stop)

    def test_separate_diagnostic_index_without_weights_and_with_offline_regression(self):
        regression = self.node / "03_验收证据/本轮回归"
        regression.mkdir(parents=True)
        log = regression / "全仓单元测试.log"
        log.write_text("Ran 3 tests in 0.01s\n\nOK\n", encoding="utf-8")
        run, result = archive.selector_review(self.root, regression)
        self.assertFalse(run.exists())
        self.assertEqual(0, result["training_updates"])
        self.assertEqual(0, result["offline_selection_forward_passes"])
        self.assertIsNone(result["separate_hardware_replay"])
        self.assertEqual(result["regression_tests"], {"全仓单元测试.log": 3})
        self.assertNotIn("training_arms", result)
        _, row = archive.proposal(self.root, {"entries": []}, run, "a" * 64)
        self.assertEqual(row["evidence_file"], archive.SELECTOR_INDEX)
        log.write_text("Ran 3 tests in 0.01s\n\nOK (skipped=1)\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "全仓"):
            archive.selector_review(self.root, regression)
        log.write_text("Ran 3 tests in 0.01s\n\nOK\n", encoding="utf-8")
        (self.diagnostic / "诊断原值.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "原件改变"):
            archive.selector_review(self.root, regression)

    def test_regression_evidence_only_adds_declared_mechanism_runs_and_all_its_sources(self):
        regression = self.node / "03_验收证据/回归"
        slug = "unit_" + "e" * 32
        approved = archive.layout.node_folder("N17") / "04_开发与复核/本机入口机制图" / slug
        measure = self.root / approved
        measure.mkdir(parents=True)
        for name in ("机制图片.png", "原始输入.json"):
            (measure / name).write_bytes(b"unit fixture")
        test_index = regression / "回归新增物理目录.json"
        archive.layout.write(test_index, {"paths": [approved.as_posix()]})
        records, counts = archive.regression_outputs(self.root, regression)
        self.assertEqual({approved.as_posix(): 1}, counts)
        self.assertEqual({item["path"] for item in records}, {(approved / name).as_posix()
                         for name in ("机制图片.png", "原始输入.json")})
        archive.layout.write(test_index, {"paths": [approved.parent.as_posix()]})
        with self.assertRaisesRegex(ValueError, "单个机制运行"):
            archive.regression_outputs(self.root, regression)

    def make_training_and_score(self):
        train = self.node / "02_运行产物" / ("n21_rc_comparison_target_frame_residual_train_" + "a" * 32)
        training_index = train / "evidence_index.json"
        archive.layout.write(training_index, {"manifest.json": "a" * 64})
        sources = {str(training_index): archive.layout.sha(training_index)}
        timing_rows, audit = [], []
        for seed in archive.SEEDS:
            folder = train / f"seed_{seed}"
            hashes = {name: str(seed) * 32 for name in archive.SEED_FILES}
            sources.update({str(folder / name): digest for name, digest in hashes.items()})
            audit.append({"seed": seed, "sha256": hashes})
            timing_rows.append({"arm": archive.TARGET, "seed": seed, "status": "verified",
                                "batch1_status": "verified", "original_batch_status": "verified",
                                "checkpoint_sha256": hashes["best.pt"], "predictions_sha256": hashes["validation_predictions.npz"],
                                "run_manifest_sha256": "a" * 64, "run_index_sha256": sources[str(training_index)]})
        latency = self.node / "03_验收证据" / ("n21_target_frame_latency_" + "b" * 32)
        latency.mkdir(parents=True)
        raw = latency / "逐次同步预测耗时.csv"
        raw.write_bytes(b"fixture")
        timing = {"status": "verified", "passed": 3, "failed": 0, "batch": 1, "warmup": 20,
                  "measured_per_config": 200, "raw_times_sha256": archive.layout.sha(raw), "rows": timing_rows}
        checks = {"oracle_5s_miss_strictly_lower": False, "minADE_not_higher": True, "minFDE_not_higher": True,
                  "top1_FDE_not_higher": True, "top1_5s_miss_not_higher": True}
        group = {f"physical:{i}": {"targets_per_seed": 1686 if i < 6 else 1692} for i in range(7)}
        group["overall"] = {"targets_per_seed": 11808, "target_seed_pairs": 35424, "oracle_misses": 15000,
                            "top1_misses": 25000, **{name: {"mean": 1.} for name in ("minADE_m", "minFDE_m", "FDE_m")}}
        result = {"status": "verified", "role": "TFD model_val", "horizons_s": [1,2,3,5],
                  "miss_threshold_m_strictly_greater": 2., "training": audit, "score_sources": sources,
                  "summary": {name: {"5s": group} for name in (archive.TARGET, archive.ENDPOINT)},
                  "decision": {"checks": checks, "replace_endpoint_supervision_for_TFD_development": False}}
        return result, timing, latency, raw

    def test_target_frame_requires_measured_replay_and_preserves_failed_five_point_decision(self):
        result, timing, latency, raw = self.make_training_and_score()
        name = "候选解码器时延与重放核验.json"
        def write_timing():
            archive.layout.write(latency / name, timing)
            archive.layout.write(latency / "计时产物与哈希.json", {p.name: archive.layout.sha(p) for p in (latency / name, raw)})
        with self.assertRaisesRegex(ValueError, "时延目录"):
            archive.target_frame_training(self.root, result, [self.diagnostic])
        write_timing()
        rows = archive.target_frame_training(self.root, result, [self.diagnostic, latency])
        self.assertEqual([r["seed"] for r in rows], list(archive.SEEDS))
        result["decision"]["replace_endpoint_supervision_for_TFD_development"] = True
        with self.assertRaisesRegex(ValueError, "判定"):
            archive.target_frame_training(self.root, result, [self.diagnostic, latency])
        result["decision"]["replace_endpoint_supervision_for_TFD_development"] = False
        timing["rows"][0]["checkpoint_sha256"] = timing["rows"][1]["checkpoint_sha256"]
        write_timing()
        with self.assertRaisesRegex(ValueError, "权重与预测"):
            archive.target_frame_training(self.root, result, [self.diagnostic, latency])

    def test_transfer_selection_seal_binds_same_seed_both_model_and_unchanged_six_candidates(self):
        directory = self.node / "03_验收证据" / ("n21_transfer_selection_" + "c" * 32)
        directory.mkdir(parents=True)
        sets, per_seed = [], []
        for seed in archive.SEEDS:
            sources = {}
            for model in (archive.ENDPOINT,"velocity_residual"):
                train = self.node / "02_运行产物" / (f"n21_rc_comparison_{model}_train_" + "c" * 32)
                folder = train / f"seed_{seed}"
                folder.mkdir(parents=True)
                paths = [train / "manifest.json", train / "evidence_index.json",
                         folder / "best.pt", folder / "validation_predictions.npz"]
                for path in paths:
                    path.write_bytes(path.name.encode())
                sources[model] = {str(path):archive.layout.sha(path) for path in paths}
            frozen = directory / f"种子{seed}逐目标选择冻结.npz"
            frozen.write_bytes(bytes([seed]))
            sets.append({"seed":seed,"targets":11808,"file":frozen.name,"sha256":archive.layout.sha(frozen),
                         "sources":sources})
            per_seed.append({"seed":seed,"targets":11808})
        seal = directory / "三种子选择封存与输入哈希.json"
        archive.layout.write(seal, {"status":"frozen_before_future","sets":sets})
        report = directory / "双模型轨迹选模开发结果.json"
        rule_names = ("nearest_velocity_top1", archive.ENDPOINT, "velocity_residual")
        summary = {k:{"target_seed_pairs":35424,"per_seed":per_seed,"FDE_m":1.,"ADE_m":1.,"misses":10} for k in rule_names}
        result = {"status":"verified", "domain":"TFD model_val", "selection_seal_sha256":archive.layout.sha(seal),
                  "summary":{"overall":summary},
                  "unchanged_oracle":[{"seed":s,"identical_targets":11808} for s in archive.SEEDS],
                  "decision":{"checks":{"lower_FDE":False,"lower_miss":False,"nonincreasing_ADE":True},
                              "additional_single_trajectory_candidate":False}}
        (directory / "三种子逐目标单条误差与配对变化.csv").write_bytes(b"test")
        archive.layout.write(directory / "图表来源与哈希.json", {})
        def freeze():
            archive.layout.write(report,result)
            archive.layout.write(directory / "双模型选模产物与哈希.json",
                                 {p.name:archive.layout.sha(p) for p in directory.iterdir() if p.stem!="双模型选模产物与哈希"})
        freeze()
        _, transfer = archive.transfer_evidence(self.root,directory)
        self.assertFalse(transfer["decision"]["additional_single_trajectory_candidate"])
        hardware = self.node / "03_验收证据" / ("n21_transfer_inference_" + "d"*32)
        hardware.mkdir()
        raw = hardware / "逐次耗时.csv"
        raw.write_bytes(b"test")
        measured = {"status":"verified","warmup":20,"measured_per_config":200,"rows":[]}
        for s in sets:
            hashes = {arm:next(d for p,d in record.items() if Path(p).name == "best.pt") for arm,record in s["sources"].items()}
            measured["rows"].append({"seed":s["seed"],"status":"verified","checkpoints":hashes,"batch1_replay":{"count":1},
                                     "original_batch_replay":{"count":64},"p50_ms":3.,"p95_ms":5.,"max_ms":8.})
        receipt = hardware / "双模型离线推理与回放核验.json"
        def freeze_timing():
            archive.layout.write(receipt, measured)
            archive.layout.write(hardware/"双模型推理产物与哈希.json", {p.name:archive.layout.sha(p) for p in (raw,receipt)})
        freeze_timing()
        _, replay = archive.transfer_inference_evidence(self.root,hardware,transfer)
        self.assertEqual(len(replay["rows"]),3)
        measured["rows"][0]["checkpoints"][archive.ENDPOINT] = "e"*64
        freeze_timing()
        with self.assertRaisesRegex(ValueError, "时延权重"):
            archive.transfer_inference_evidence(self.root,hardware,transfer)
        result["unchanged_oracle"][0]["identical_targets"]=11807
        freeze()
        with self.assertRaisesRegex(ValueError, "改变"):
            archive.transfer_evidence(self.root,directory)
        result["unchanged_oracle"][0]["identical_targets"]=11808
        freeze()
        folder.joinpath("best.pt").write_bytes(b"degraded")
        with self.assertRaisesRegex(ValueError, "不再匹配"):
            archive.transfer_evidence(self.root,directory)


if __name__ == "__main__":
    unittest.main()
