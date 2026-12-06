import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from scripts import benchmark_n21_decoder_comparison as candidates
from scripts import benchmark_n22_prediction as base


def matching_batch():
    return {"batch": 64, "max_difference_m": 1e-4, "max_probability_difference": 1e-5,
            "top_mode_equal": True}


class DecoderBenchmarkTests(unittest.TestCase):
    def test_keeps_the_two_numerical_verdicts_separate(self):
        for batch1, change, expected in [
            ("verified", {}, ("verified", "verified")),
            ("prediction_mismatch", {}, ("verified", "prediction_mismatch")),
            ("verified", {"max_difference_m": 1.001e-4}, ("prediction_mismatch", "prediction_mismatch")),
            ("verified", {"max_probability_difference": float("nan")}, ("prediction_mismatch", "prediction_mismatch")),
            ("verified", {"top_mode_equal": False}, ("prediction_mismatch", "prediction_mismatch")),
        ]:
            with self.subTest(batch1=batch1, change=change):
                row = {"status": batch1, "original_batch_replay": {**matching_batch(), **change}}
                result = candidates.case_status(row)
                self.assertEqual((result["original_batch_status"], result["status"]), expected)
                self.assertEqual(result["batch1_status"], batch1)
        for replay in (None, {"batch": 1}):
            with self.assertRaisesRegex(ValueError, "原始物理批量"):
                candidates.case_status({"status": "verified", "original_batch_replay": replay})

    def test_shared_benchmark_replays_every_candidate_and_preserves_old_default(self):
        xy = np.zeros((1, 6, 50, 2))
        weights = np.full((1, 6), 1/6)
        out = (xy, weights, np.ones(1, dtype=bool))
        fake_loader = Mock(return_value=(torch.nn.Linear(1, 1), Mock(), "mechanism"))
        with (patch.object(base, "expected_prediction", return_value=(xy[0], weights[0])),
              patch.object(base, "timed", return_value=([.5] * 200, out)),
              patch.object(base.torch.cuda, "empty_cache"), patch.object(base.torch.cuda, "max_memory_allocated", return_value=11),
              patch.object(base, "model_call", fake_loader), patch.object(base, "replay_formal_batch", return_value=matching_batch()) as replay):
            original, _ = base.benchmark_case("full", 17, Path("seed_17"), {}, {}, {}, "mechanism")
            self.assertEqual(original["status"], "verified")
            self.assertIsNone(original["original_batch_replay"])
            replay.assert_not_called()
            row, times = base.benchmark_case("incremental", 17, Path("seed_17"), {}, {}, {}, "mechanism",
                                             model_loader=fake_loader, replay_always=True)
            replay.assert_called_once()
            self.assertEqual(candidates.case_status(row)["status"], "verified")
            self.assertEqual((len(times), row["cuda_peak_allocated_bytes"], row["parameters"]), (200, 11, 2))

    def test_loads_by_frozen_recipe_and_rejects_swapped_decoders(self):
        from occluactisafe.prediction import rc_inference

        for arm, decoder in candidates.DECODERS.items():
            with self.subTest(arm=arm):
                recipe = dict(comparison_arm=arm, decoder=decoder, schedule_kind="constant", future_dt_s=.1,
                              learning_rate=.0003)
                manifest = {"contract": {"recipe": recipe}}
                folder = Path("sample") / "seed_29"
                best = folder / "best.pt"
                model = torch.nn.Identity()
                with (patch.object(candidates, "verified", return_value=best) as checked,
                      patch.object(candidates, "read", return_value=manifest),
                      patch.object(candidates, "rc_invoker", return_value="call") as wrapper,
                      patch.object(rc_inference, "load_rc_for_inference", return_value=model) as load):
                    self.assertEqual(candidates.candidate_loader(arm, folder, {"rc": "history"}, "cpu", "abc"),
                                     (model, "call", "cpu"))
                    checked.assert_called_once_with(best, "abc")
                    load.assert_called_once_with(best, manifest, seed=29)
                    wrapper.assert_called_once_with(model, "history", "cpu")
                    for key, value in (("decoder", "other"), ("comparison_arm", "full"), ("learning_rate", .03),
                                       ("future_dt_s", 1.), ("schedule_kind", "warmup")):
                        with patch.dict(recipe, {key: value}), self.assertRaisesRegex(ValueError, "候选权重"):
                            candidates.candidate_loader(arm, folder, {"rc": "history"}, "cpu", "abc")
                    self.assertEqual(load.call_count, 1)

    def test_check_never_touches_gpu_and_binds_the_original_target(self):
        frozen = dict(input={"target": {"track_id": "original"}}, batch=1, warmup=20, measured_per_config=200)
        with (patch.object(candidates, "find_runs", return_value=[]), patch.object(candidates, "verified"),
              patch.object(candidates, "read", return_value=frozen),
              patch.object(candidates, "prepare_inputs", return_value=({}, frozen["input"])) as prepared,
              patch.object(candidates, "execution_lock") as lock, patch.object(candidates, "select_device") as device):
            self.assertIsNone(candidates.run(Path("root"), []))
            prepared.return_value = {}, {"target": {"track_id": "another"}}
            with self.assertRaisesRegex(ValueError, "基准目标"):
                candidates.run(Path("root"), [])
            lock.assert_not_called()
            device.assert_not_called()

    def test_target_frame_uses_its_own_three_seed_evidence(self):
        from scripts import audit_n21_endpoint_misses as histories
        from scripts import score_n21_target_frame as scores

        root, trial = Path("root"), Path("run")
        old = {"contract": {"data": {"cache": "frozen"}}}
        new = {"new": True}
        rows = [{"seed": seed, "run_manifest_sha256": "trial-sha", "arm": "run-id"} for seed in (17,29,43)]
        reports = [{"runs": {scores.BASE: [{"directory": "base/seed_17"}]}}, {"manifest.json": "base-sha"}, old, new]
        with (patch.object(candidates, "read", side_effect=reports), patch.object(candidates, "verified"),
              patch.object(candidates, "relocated", return_value=Path("base/seed_17")),
              patch.object(histories, "extra_runs", return_value=rows) as restored,
              patch.object(scores, "verify_recipe") as recipe):
            result = candidates.target_frame_runs(root, trial)
        restored.assert_called_once_with(trial, root, old["contract"]["data"])
        recipe.assert_called_once_with(new, old)
        self.assertEqual([(r["arm"], r["seed"]) for r in result], [(scores.ARM, seed) for seed in (17,29,43)])
        with self.assertRaisesRegex(ValueError, "分别计时"):
            candidates.run(root, [Path("other")], target_frame=trial)
