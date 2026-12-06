import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from scripts.audit_n21_endpoint_misses import (CASES, NODE, REPORT, ROWS, aggregate, diagnose,
                                               directions, extra_runs, figures, publish, read, sha256)


class EndpointMissAuditTests(unittest.TestCase):
    def example(self):
        truth = np.zeros((5, 50, 2))
        pred = np.broadcast_to(truth[:, None], (5, 6, 50, 2)).copy()
        pred[:, :, -1, 0] += np.array([0., 2., 3., 5., 6.])[:, None]
        # 最高置信的 0 号在一秒时偏差 3 米，同一时刻仍有其余五条命中。
        pred[:, 0, 9, 0] = 3.
        logits = np.zeros((5, 6))
        velocity = np.tile([2., 0.], (5, 1))
        motion = directions(truth[:, 0], truth, velocity, np.ones(5, bool))
        return pred, logits, truth, motion

    def test_strict_bins_time_horizons_top1_and_oracle(self):
        pred, logits, truth, motion = self.example()
        data, summary = diagnose(pred, logits, truth, motion)
        self.assertEqual(summary["five_s_bins"], [2, 1, 1, 1])
        self.assertEqual(summary["horizons"]["1"]["top1"]["miss"], 5)
        self.assertEqual(summary["horizons"]["1"]["oracle6"]["miss"], 0)
        self.assertEqual(summary["horizons"]["5"]["oracle6"]["miss"], 3)
        self.assertTrue((data["best_ADE_mode"] == 1).all())
        self.assertTrue((data["best_FDE_mode"] == 0).all())
        self.assertEqual(summary["modes_disagree"], 5)
        self.assertEqual(summary["median_diameter_m"], 0.)
        self.assertEqual(summary["groups"]["chord_unavailable"]["targets"], 5)
        self.assertEqual(summary["miss_only_long_above_2m"], 3)

    def test_endpoints_can_have_different_winners_and_no_angle_is_imputed(self):
        truth = np.zeros((3, 50, 2))
        truth[:, -1] = [[0., 8.], [9., 0.], [3., 4.]]
        origin = np.zeros((3, 2))
        motion = directions(origin, truth, np.array([[2., 0.], [0., 1.], [0., 0.]]),
                            np.array([True, False, True]))
        self.assertEqual(motion["angle"][0], 90.)
        self.assertTrue(np.isnan(motion["angle"][1:]).all())
        pred = np.broadcast_to(truth[:, None], (3, 6, 50, 2)).copy() + 1.
        pred[:, 0, :, :] = truth
        pred[:, 0, -1, :] += 5.
        logits = np.zeros((3, 6))
        logits[:, 2] = 1
        data, stats = diagnose(pred, logits, truth, motion)
        self.assertTrue((data["best_ADE_mode"] == 0).all())
        self.assertTrue((data["best_FDE_mode"] == 2).all())
        self.assertEqual(stats["ADE_winner_misses_while_endpoint_hits"], 3)
        self.assertEqual(stats["directional_targets"], 1)
        self.assertEqual(stats["groups"]["chord_at_least_30deg"]["targets"], 1)
        self.assertEqual((data["longitudinal_m"][0], data["lateral_m"][0]), (1., 1.))
        self.assertTrue(np.isnan(data["longitudinal_m"][1:]).all())

    def test_rejects_nonfinite_incomplete_and_duplicate_seeds(self):
        pred, logits, truth, motion = self.example()
        _, summary = diagnose(pred, logits, truth, motion)
        for seeds in ((17, 29), (17, 17, 43)):
            with self.assertRaisesRegex(ValueError, "种子|三份"):
                aggregate([{**summary, "seed":s} for s in seeds])
        with self.assertRaisesRegex(ValueError, "五秒"):
            diagnose(pred[:, :, :-1], logits, truth[:, :-1], motion)
        pred[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "非有限"):
            diagnose(pred, logits, truth, motion)

    def test_chart_sources_can_be_verified_without_model_data(self):
        _, summary = diagnose(*self.example())
        all_seeds = aggregate([{**summary, "seed":s} for s in (17, 29, 43)])
        self.assertEqual(all_seeds["unique_targets"], 5)
        self.assertEqual(all_seeds["target_seed_pairs"], 15)
        self.assertEqual(all_seeds["five_s_bins_target_seed_pairs"], [6, 3, 3, 3])
        report = {"validation_targets":5, "summary":{"gru":all_seeds}}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            publish(out / REPORT, report)
            publish(out / CASES, [])
            (out / ROWS).write_text("fixture", encoding="utf-8")
            figures(out, report, [])
            manifest = read(out / "图表来源与哈希.json")
            for name, digest in manifest["sources"].items():
                self.assertEqual(sha256(out / name), digest)
            self.assertEqual(len(manifest["outputs"]), 4)
            for item in manifest["outputs"]:
                path = out / item["file"]
                self.assertEqual(sha256(path), item["sha256"])
                if path.suffix == ".svg":
                    self.assertTrue(ElementTree.parse(path).getroot().tag.endswith("svg"))

    def test_optional_run_requires_completed_seeds_and_the_same_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / NODE / "02_运行产物" / "candidate"
            run.mkdir(parents=True)
            publish(run/"manifest.json", {"run_id":run.name, "contract":{"data":{"cache_sha256":"changed"}}})
            for seeds, msg in (([17,29], "种子"), ([17,29,43], "数据身份")):
                publish(run/"status.json", {"status":"completed","requested_seeds":seeds,"run_id":run.name})
                publish(run/"evidence_index.json", {n:sha256(run/n) for n in ("manifest.json", "status.json")})
                with self.assertRaisesRegex(ValueError, msg):
                    extra_runs(run, root, {"cache_sha256":"expected"})

    def test_accepts_frozen_endpoint_supervision_and_rejects_changed_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / NODE / "02_运行产物" / "n21_rc_comparison_endpoint_supervision_train_fixture"
            run.mkdir(parents=True)
            data = {"cache_sha256":"frozen"}
            recipe = dict(future_steps=50, num_modes=6, comparison_arm="endpoint_supervision",
                          decoder="velocity_residual", future_dt_s=.1, schedule_kind="constant",
                          learning_rate=.0003, endpoint_loss_weight=.25)
            publish(run/"status.json", {"run_id":run.name, "status":"completed", "requested_seeds":[17,29,43]})
            index = {"status.json":sha256(run/"status.json")}
            for seed in (17, 29, 43):
                folder = run / f"seed_{seed}"
                folder.mkdir()
                result = dict(seed=seed, status="completed", checkpoint_reload_equal=True, metrics={})
                for file, key in (("best.pt","best_sha256"), ("per_agent_metrics.csv","per_agent_sha256"),
                                  ("validation_predictions.npz","predictions_sha256")):
                    (folder/file).write_bytes(b"fixture")
                    result[key] = index[f"{folder.name}/{file}"] = sha256(folder/file)
                publish(folder/"result.json", result)
                index[f"{folder.name}/result.json"] = sha256(folder/"result.json")
            for weight in (.25, .5):
                settings = {**recipe, "endpoint_loss_weight":weight}
                publish(run/"manifest.json", {"run_id":run.name, "config":settings,
                                              "contract":{"data":data, "recipe":settings}})
                index["manifest.json"] = sha256(run/"manifest.json")
                publish(run/"evidence_index.json", index)
                if weight == .25:
                    self.assertEqual([r["seed"] for r in extra_runs(run,root,data)], [17,29,43])
                else:
                    with self.assertRaisesRegex(ValueError, "冻结配方"):
                        extra_runs(run,root,data)
