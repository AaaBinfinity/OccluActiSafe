"""联合确认单图交付的机制夹具。模型输出固定，未执行真实GPU。"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import predict_n17_site as app
import n17_site_runtime as runtime
import numpy as np
from PIL import Image
from occluactisafe.perception.types import Detection, ZeroAreaPrediction
from occluactisafe.experiments.detector_vru import observe_detections, VRU


class JointImageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.node = self.root / "project" / "artifacts" / "节点资料" / "N17_检测器比较"
        self.node.mkdir(parents=True)
        self.w = self.root / "best.pt"
        self.w.write_bytes(b"fixture")
        self.h = app.sha256(self.w)
        self.image = self.root / "input.png"
        Image.fromarray(np.zeros((100, 240, 3), np.uint8)).save(self.image)
        self.index = self.root / "dev.jsonl"
        self.index.write_text(
            json.dumps(
                dict(
                    key=app.DEFAULT_KEY,
                    role="model_val",
                    domain="SPD",
                    image=str(self.image),
                    image_sha256=app.sha256(self.image),
                )
            )
            + "\n",
            encoding="utf8",
        )
        self.report = dict(
            selected_group="baseline",
            weights={"seed_17": self.h, "seed_29": "2" * 64, "seed_43": "3" * 64},
            weight_paths={f"seed_{s}": self.w for s in (17, 29, 43)},
            qualification=dict(fine_widest_scope=None, vru_all_scales=True),
            gpu_uuid="u",
            confirmed_eval_commit="a" * 40,
            algorithm_sha256="a" * 64,
            vru_algorithm_sha256="b" * 64,
            selection_sha256="c" * 64,
            confirmation_sha256="d" * 64,
            v1_sha256="e" * 64,
            original_v1_eligible=False,
            dev_index_sha256=app.sha256(self.index),
            dev_index_path=self.index,
            verified_scoring_runtime={"mode": "verified_worktree"},
        )

    def fixture_proof(self):
        with (
            patch.object(app, "verify_admission", return_value=self.report),
            patch.object(app, "verified_runtime", return_value={"s": "a"}),
            patch.object(
                app.site,
                "read_confirmed",
                return_value={
                    "dev_keys": [app.DEFAULT_KEY],
                    "confirmation_sha256": app.site.CONFIRMATION,
                },
            ),
        ):
            return app.verified_model(self.node, 17)[1]

    def test_vru_can_pass_with_fine_and_original_v1_failure(self):
        p = self.fixture_proof()
        self.assertTrue(p["qualified_outputs"]["vru_all_scales"])
        self.assertFalse(p["original_v1_eligible"])
        self.assertIn("仅供诊断", p["qualified_outputs"]["fine_display"])

    def test_no_admission_or_v1_evidence_refused(self):
        self.report["qualification"]["vru_all_scales"] = False
        with self.assertRaisesRegex(ValueError, "未产生"):
            self.fixture_proof()
        self.report["qualification"]["vru_all_scales"] = True
        self.report["v1_sha256"] = ""
        with self.assertRaisesRegex(ValueError, "不完整"):
            self.fixture_proof()

    def test_fine_only_and_scope_preserved(self):
        self.report["qualification"] = {"fine_widest_scope": ">96", "vru_all_scales": False}
        p = self.fixture_proof()
        self.assertIn("大于96", p["qualified_outputs"]["fine_display"])
        self.assertIn("仅供诊断", p["qualified_outputs"]["broad_display"])

    def test_source_lf_canonical(self):
        n = self.root / "src/occluactisafe/test.py"
        n.parent.mkdir(parents=True)
        n.write_bytes(b"val=1\r\n")
        with (
            patch.object(app, "PROJECT_ROOT", self.root),
            patch.object(app, "RUNTIME_MODULES", ("test.py",)),
            patch.object(app, "historical_source", return_value="val=1\n"),
        ):
            self.assertEqual(
                app.verified_runtime("a" * 40)["src/occluactisafe/test.py"],
                hashlib.sha256(b"val=1\n").hexdigest(),
            )
            n.write_bytes(b"val=2\n")
            with self.assertRaisesRegex(ValueError, "不同|不符"):
                app.verified_runtime("a" * 40)

    def test_input_dev_only(self):
        p = self.fixture_proof()
        self.assertEqual(
            app.input_image(self.node, None, p),
            (self.image.resolve(), app.DEFAULT_KEY, app.sha256(self.image)),
        )
        held = self.node.parent.parent.parent / "private_input.png"
        held.write_bytes(b"no image read")
        with self.assertRaisesRegex(ValueError, "已登记"):
            app.input_image(self.node, held, p)

    def test_repair_only_line_endings_in_both_directions(self):
        source = b"alpha\nbeta\n"
        windows = source.replace(b"\n", b"\r\n")
        mixed = b"alpha\r\nbeta\n"
        for expected, current in [
            (source, source),
            (source, windows),
            (windows, source),
            (mixed, windows),
            (mixed, source),
        ]:
            self.assertEqual(runtime.frozen_bytes(current, runtime.digest(expected), "a.py"), expected)
        for changed in (source + b"\n", source.replace(b"beta", b"data"), source.replace(b"\n", b"\r")):
            with self.assertRaisesRegex(ValueError, "内容"):
                runtime.frozen_bytes(changed, runtime.digest(source), "a.py")

    def test_modified_manifest_rejected_before_scoring_or_restore(self):
        path = self.node / runtime.MANIFEST_PATH
        path.parent.mkdir(parents=True)
        path.write_bytes(b"{}")
        with (
            patch.object(runtime, "inspect_loaded") as scorer,
            patch.object(runtime, "restore") as restore,
        ):
            with self.assertRaisesRegex(ValueError, "清单 SHA"):
                runtime.check_runtime(self.root, self.node, admit=True)
            scorer.assert_not_called()
            restore.assert_not_called()

    def test_unsealed_project_content_rejected_before_scoring_or_restore(self):
        data = b"approved\n"
        p = self.root / "file.py"
        p.write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "内容"):
            runtime.check_files(self.root, {"file.py": runtime.digest(data)})
        with self.assertRaisesRegex(ValueError, "缺少"):
            runtime.check_files(self.root, {"missing.py": runtime.digest(data)})

    def test_foreign_scoring_provenance_rejected(self):
        self.report["algorithm_sha256"] = "f" * 64
        identity = dict(
            source_commit="a" * 40, algorithm_sha256="b" * 64, vru_algorithm_sha256="b" * 64
        )
        with patch.object(app, "check_runtime", return_value=(identity, self.report)):
            with self.assertRaisesRegex(ValueError, "实测"):
                app.verify_admission(self.node)

    def test_raw_mapping_covers_original_and_duplicates_without_relabelling(self):
        rows = (
            Detection((1, 1, 11, 17), 0.9, "cyclist"),
            Detection((1, 1, 11, 17), 0.8, "pedestrian"),
            Detection((45, 50, 60, 91), 0.249, "vehicle"),
            Detection((13, 20, 32, 40), 0.55, "traffic_cone"),
            ZeroAreaPrediction((50, 4, 50, 25), 0.25, "vehicle"),
        )
        obs = observe_detections(rows)
        out = app.source_rows(rows, obs)
        self.assertEqual(
            [r["class_id"] for r in out],
            ["cyclist", "pedestrian", "vehicle", "traffic_cone", "vehicle"],
        )
        self.assertEqual(
            [r["broad_disposition"] for r in out],
            ["retained", "suppressed_overlap", "below_score", "extra_fine_class", "retained"],
        )
        self.assertEqual(out[1]["suppressed_by_raw_index"], 0)
        self.assertFalse(out[4]["localizable"])
        self.assertEqual(out[0]["broad_class"], VRU)
        self.assertEqual(out[0]["predicted_longest_side_px"], 16)

    def test_joint_classifier_never_runs_on_unsuccessful_evidence(self):
        with (
            patch.object(app, "verified_model", side_effect=ValueError("未共同通过")),
            patch.object(app, "UltralyticsDetector") as called,
        ):
            with self.assertRaisesRegex(ValueError, "未共同通过"):
                app.run(output=Path("新推理"))
            called.assert_not_called()

    def test_normal_entry_outputs_two_views_and_one_actual_count(self):
        proof = self.fixture_proof()
        model, torch = MagicMock(), MagicMock()
        torch.cuda.get_device_properties.return_value.uuid = "u"
        adapter = MagicMock()
        raw = (
            Detection((10, 5, 40, 62), 0.9, "cyclist"),
            Detection((10, 5, 40, 62), 0.81, "pedestrian"),
            Detection((80, 4, 120, 44), 0.19, "vehicle"),
        )
        adapter.detect_for_scoring.return_value = (
            SimpleNamespace(status="ok", error_message=None),
            raw,
        )
        guard = MagicMock()
        guard.report.return_value = {"observed_forward_starts": {"warmup": 0, "model_val": 1}}

        @contextmanager
        def nms(backend):
            self.assertEqual(backend, "torchvision")
            yield dict(postprocess_calls=1, kernel_calls=1)

        with (
            patch.object(app.site.ev, "ROOT", self.node),
            patch.object(app, "verified_model", return_value=(self.w, proof)),
            patch.object(app, "UltralyticsDetector", return_value=adapter) as factory,
            patch.object(app, "locked_nms_backend", nms),
            patch.object(app, "SingleForward", return_value=guard),
            patch.dict(
                sys.modules,
                {
                    "torch": torch,
                    "ultralytics": SimpleNamespace(YOLO=lambda _: model, __version__="fixture"),
                },
            ),
        ):
            output = Path("新推理")
            f = app.run(output=output)
            r = json.loads(f.read_text(encoding="utf8"))
            adapter.detect_for_scoring.assert_called_once()
            guard.verify_complete.assert_called_once()
            self.assertEqual(factory.call_args.kwargs["predict_kwargs"]["quantize"], 32)
            self.assertEqual(r["operating_indices"], [0, 1])
            self.assertEqual(r["broad_observation"]["suppressed"], [[1, 0]])
            self.assertEqual(
                r["actual_forward"]["observed_forward_starts"], {"warmup": 0, "model_val": 1}
            )
            self.assertGreaterEqual(r["broad_cold_ms"], r["fine_cold_ms"])
            self.assertEqual(set(r["images_sha256"]), {"原始细类检测图.png", "确认用途检测图.png"})
            for name, h in r["images_sha256"].items():
                self.assertEqual(app.sha256(f.parent / name), h)
            with self.assertRaises(FileExistsError):
                app.run(output=output)
            with self.assertRaisesRegex(ValueError, "独立目录"):
                app.run(output=self.root / "outside")

    def delivered_fixture(self):
        study = self.node / "02_运行产物" / app.site.STUDY
        target = study / "单图示例/seed_17_登记开发样例"
        target.mkdir(parents=True)
        joint = study / "joint_vru_evaluation"
        inputs = {"weight": self.w, "index": self.index, "source_image": self.image}
        result = self.fixture_proof()
        result.update(
            development_key=app.DEFAULT_KEY,
            input_file=str(self.image),
            weights=str(self.w),
            image_sha256=app.sha256(self.image),
        )
        group = dict(selected_group=result["selected_group"], weights=self.report["weights"])
        selection = joint / "开发选组.json"
        app.write_json(selection, group)
        inputs["selection"] = selection
        result["selection_sha256"] = app.sha256(selection)
        for phase, field, value in (
            ("confirm", "confirmation_sha256", {"qualification": self.report["qualification"]}),
            ("v1", "v1_sha256", {"eligible": False}),
        ):
            path = joint / "selected" / phase / "阶段结果.json"
            app.write_json(path, dict(**group, selection_sha256=result["selection_sha256"], **value))
            inputs[phase] = path
            result[field] = app.sha256(path)
        guard = app.SingleForward(target / "实际前向计数.json")
        guard.counts["model_val"] = 1
        guard.verify_complete()
        result["actual_forward"] = guard.report()
        inputs["ledger"] = guard.state_path
        result["images_sha256"] = {}
        for name in ("原始细类检测图.png", "确认用途检测图.png"):
            path = target / name
            path.write_bytes(self.image.read_bytes())
            inputs[name] = path
            result["images_sha256"][name] = app.sha256(path)
        inputs["result"] = target / "单图检测结果.json"
        app.write_json(inputs["result"], result)
        self.enterContext(patch.object(app, "DEFAULT_RESULT_SHA256", app.sha256(inputs["result"])))
        self.enterContext(patch.object(app, "DEFAULT_FORWARD_SHA256", app.sha256(inputs["ledger"])))
        self.enterContext(patch.object(app.site.ev, "ROOT", self.node))
        return inputs

    def test_default_reads_delivered_example_without_lock_or_detector(self):
        files = self.delivered_fixture()
        hashes = {name: app.sha256(path) for name, path in files.items()}
        with (
            patch.object(app.site.ev, "execution_lock", side_effect=AssertionError("取得了GPU锁")),
            patch.object(app, "verified_model", side_effect=AssertionError("尝试新推理")),
            patch.object(app, "write_json", side_effect=AssertionError("尝试改写证据")),
        ):
            self.assertEqual(app.run(), files["result"].resolve())
            self.assertEqual(app.run(), files["result"].resolve())
        self.assertEqual(hashes, {name: app.sha256(path) for name, path in files.items()})

    def test_default_rejects_changes_to_each_evidence_file(self):
        files = self.delivered_fixture()
        with patch.object(app.site.ev, "execution_lock", side_effect=AssertionError("取得了GPU锁")):
            for name, path in files.items():
                with self.subTest(file=name):
                    original = path.read_bytes()
                    changed = original + b" "
                    path.write_bytes(changed)
                    with self.assertRaises(ValueError):
                        app.run()
                    self.assertEqual(path.read_bytes(), changed)
                    path.write_bytes(original)

    def test_default_rejects_incomplete_or_missing_delivery(self):
        with patch.object(app.site.ev, "ROOT", self.node):
            with self.assertRaisesRegex(ValueError, "缺失"):
                app.run()
            self.assertEqual(list(self.node.iterdir()), [])
        files = self.delivered_fixture()
        files["ledger"].unlink()
        with self.assertRaises(FileNotFoundError):
            app.run()
        self.assertFalse(files["ledger"].exists())


if __name__ == "__main__":
    unittest.main()
