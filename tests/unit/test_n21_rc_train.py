"""固定调度、微批等权、检查点与最终原值可复核性，使用小型软件夹具。"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from occluactisafe.prediction import rc_train as tr
from occluactisafe.prediction.rc_stgt import scene_loss


class Bank:
    def __init__(self):
        self.keys = [{"source_file": f"f{i}", "group_id": str(i), "track_id": "ego", "category": 0}
                     for i in range(7)]

    def __len__(self):
        return len(self.keys)

    def inputs(self, ids):
        x = np.asarray(ids, dtype=np.float32)
        return {"history": x[:, None], "target_origin": np.stack([x + 100., x - 12.], -1)}

    def labels(self, ids):
        anchor = self.inputs(ids)["target_origin"][:, None]
        return anchor + np.array([[[0., 2.], [1., 3.]]]), np.ones((len(ids), 2), dtype=bool)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(1, 7), nn.Tanh(), nn.Linear(7, 10))

    def forward(self, inputs):
        if set(inputs) != {"history"}:
            raise AssertionError("前向出现标签或绝对评估锚点")
        y = self.layer(inputs["history"])
        logits = y[:, None, 8:]
        return {"pred": y[:, :8].reshape(-1, 1, 2, 2, 2), "mode_logits": logits,
                "prediction_valid": torch.ones_like(logits[:, :, 0], dtype=torch.bool), "weights": logits.softmax(-1)}


def cfg():
    return {**tr.read_config(), "epochs": 2, "batch_size": 4, "microbatch_size": 2, "num_modes": 2, "future_steps": 2}


def contract():
    return {"seed": 17, "budget": {"max_wall_seconds": 120, "max_optimizer_steps": 25,
            "max_gpu_allocator_mib": 12288, "max_host_working_set_mib": 8192}, "cache": "fixture"}


class RCTrainingTests(unittest.TestCase):
    def test_comparison_changes_only_schedule_and_requested_decoder(self):
        base = tr.read_config()
        for arm, decoder in (("constant_lr", "direct"), ("incremental", "incremental"),
                             ("velocity_residual", "velocity_residual")):
            candidate = tr.comparison_config(base, arm)
            self.assertEqual({k: candidate[k] for k in base}, base)
            self.assertEqual((candidate["decoder"], candidate["future_dt_s"]), (decoder, .1))
            for step in (1, 413, 1239, 1240):
                self.assertEqual(tr.learning_rate(candidate, step, 413), .0003)
            with self.assertRaises(ValueError):
                tr.learning_rate(candidate, 1241, 413)
        self.assertNotIn("decoder", base)
        with self.assertRaisesRegex(ValueError, "冻结"):
            tr.comparison_config({**base, "learning_rate": .01}, "constant_lr")

    def test_schedule_matches_technical_protocol_and_three_epoch_cap(self):
        options = tr.read_config()
        self.assertEqual((options["epochs"], options["batch_size"], options["hidden_dim"], options["attention_heads"]), (3, 64, 128, 8))
        self.assertAlmostEqual(tr.learning_rate(options, 1, 413), .00003)
        self.assertAlmostEqual(tr.learning_rate(options, 2065, 413), .0003)
        self.assertAlmostEqual(tr.learning_rate(options, 80*413, 413), .000001)
        self.assertLess(tr.learning_rate(options, 1239, 413), tr.learning_rate(options, 2065, 413))
        self.assertLess(tr.learning_rate(options, 60*413, 413), tr.learning_rate(options, 10*413, 413))

    def test_unequal_microbatch_tail_matches_single_logical_update(self):
        options = cfg()
        torch.manual_seed(43)
        full, micro = Net(), Net()
        micro.load_state_dict(full.state_dict())
        ids = np.arange(7)
        for model, size in [(full, 7), (micro, 3)]:
            opt = torch.optim.SGD(model.parameters(), lr=.001)
            result = tr.optimize_batch(model, scene_loss, opt, Bank(), ids, {**options, "microbatch_size": size}, torch.device("cpu"))
            self.assertGreater(result["gradient_norm_before_clip"], 0.)
        torch.testing.assert_close(micro.state_dict(), full.state_dict(), atol=2e-7, rtol=2e-7)

    def test_resume_and_raw_predictions_match_under_original_schedule(self):
        with TemporaryDirectory() as tmp, patch.object(tr, "plots"):
            root = Path(tmp)
            def run(name, **kwargs):
                return tr.train_seed(cfg(), Bank(), Bank(), Net, scene_loss, root/name, torch.device("cpu"), contract(), **kwargs)
            a = run("full")
            pause = run("pause", pause_after_step=3)
            self.assertEqual(pause["steps"], 3)
            b = run("resume", resume=root/"pause/latest.pt")
            for k in ("metrics", "checkpoint_reload_equal", "steps", "schedule"):
                self.assertEqual(a[k], b[k])
            rows = []
            for name in ("full", "resume"):
                with (root/name/"step_metrics.csv").open(encoding="utf-8", newline="") as f:
                    values = list(csv.DictReader(f))
                rows.append([(r["learning_rate"],r["loss"],r["batch_target_indices"]) for r in values])
            self.assertEqual(rows[0], rows[1])
            x = torch.load(root/"full/latest.pt", weights_only=True)
            y = torch.load(root/"resume/latest.pt", weights_only=True)
            for key in ("optimizer", "model"):
                torch.testing.assert_close(x[key], y[key], atol=0, rtol=0)
            with np.load(root/"resume/validation_predictions.npz") as output:
                self.assertGreater(output["predictions"][0,0,0,0], 90.)
                self.assertEqual(output["logits"].shape, (7,2))
            # 用户在选定的训练预算后可以继续从同源一致状态，但不可凭新统计量续接。
            with self.assertRaisesRegex(ValueError, "不兼容"):
                tr.train_seed(cfg(),Bank(),Bank(),Net,scene_loss,root/"bad",torch.device("cpu"),
                              {**contract(),"cache":"other"},resume=root/"pause/latest.pt")

    def test_missing_labels_stop_without_optimizer_step(self):
        class Invalid(Bank):
            def labels(self, ids):
                y, m = super().labels(ids)
                return y, np.zeros_like(m)
        model = Net()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        with patch.object(optimizer, "step") as called:
            with self.assertRaisesRegex(ValueError, "跳过"):
                tr.optimize_batch(model, scene_loss, optimizer, Invalid(), np.arange(4), cfg(), torch.device("cpu"))
            called.assert_not_called()
        with TemporaryDirectory() as tmp, patch.object(tr, "plots"):
            dest=Path(tmp)/"seed_17"
            with self.assertRaisesRegex(ValueError, "跳过"):
                tr.train_seed(cfg(),Invalid(),Bank(),Net,scene_loss,dest,torch.device("cpu"),contract())
            failure=json.loads((dest/"failure.json").read_bytes())
            self.assertEqual(failure["last_logged_step"],0)
            self.assertEqual(failure["attempted_target_indices"],np.random.default_rng(17).permutation(7)[:4].tolist())

    def test_chinese_gallery_records_all_native_figures(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "seed_17"
            tr.train_seed(cfg(),Bank(),Bank(),Net,scene_loss,p,torch.device("cpu"),contract())
            gallery = p / "中文图集"
            rec = json.loads((gallery/"训练图表来源与哈希.json").read_bytes())
            self.assertEqual(len(rec["assets"]),8)
            self.assertFalse(rec["smoothing"])
            self.assertEqual(rec["sources"]["step_metrics.csv"],tr.sha256(p/"step_metrics.csv"))
            for asset in rec["assets"]:
                self.assertEqual(tr.sha256(gallery/asset["path"]),asset["sha256"])


if __name__ == "__main__":
    unittest.main()
