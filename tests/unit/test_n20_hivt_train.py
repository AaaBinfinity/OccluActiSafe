"""只测试训练器和持久化机制。正式 HiVT 与真实 TFD 由独立实跑记录。"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from occluactisafe.prediction import hivt_train as ht


class TinyBank:
    def __init__(self):
        self.keys = [{"source_file": f"{i}.csv", "category": "vehicle", "group_id": "g", "track_id": str(i)}
                     for i in range(5)]

    def __len__(self):
        return len(self.keys)

    def inputs(self, ids):
        x = np.array(ids, dtype=np.float32)
        return {"history": x, "target_origin": np.stack([x + 12., 100. - x], axis=-1)}

    def labels(self, ids):
        origin = self.inputs(ids)["target_origin"][:, None]
        return origin + np.array([[[1, 0.], [2, 1.]]]), np.ones((len(ids), 2), dtype=bool)


class TinyModel(nn.Module):
    future_steps = 2
    num_modes = 2

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(1, 4), nn.Dropout(.2), nn.Linear(4, 10))

    def forward(self, batch):
        assert set(batch) == {"history", "target_origin"}
        a = self.head(torch.as_tensor(batch["history"]).view(-1, 1))
        return SimpleNamespace(xy=a[:, :8].reshape(-1, 2, 2, 2), logits=a[:, 8:],
                               valid=torch.ones(len(a), dtype=torch.bool))

    def loss(self, output, truth, mask):
        reg = (output.xy[:, 0] - truth).square().mean()
        cls = output.logits.square().mean()
        return {"loss": cls + reg, "cls_loss": cls, "reg_loss": reg}


def settings():
    return {"epochs": 2, "batch_size": 3, "learning_rate": .001, "weight_decay": .01, "gradient_clip": 1.}


def contract():
    return {"seed": 17, "data": "fixture", "budget": {"max_wall_seconds": 120, "max_optimizer_steps": 5,
            "max_gpu_allocator_mib": 12288, "max_host_working_set_mib": 8192}}


class TestHiVTTrain(unittest.TestCase):
    def test_defaults_against_frozen_budget(self):
        cfg = ht.read_config()
        self.assertEqual((cfg["batch_size"], cfg["seeds"], cfg["epochs"]), (64, [17, 29, 43], 3))
        self.assertEqual(cfg["action"], "check")
        self.assertEqual(ht.math.ceil(26413 / cfg["batch_size"]) * cfg["epochs"], 1239)

    def test_denominator_and_identity_guard(self):
        with self.assertRaisesRegex(ValueError, "目标数"):
            ht.check_bank(TinyBank(), TinyBank(), "wrong")
        class FrozenBank:
            cache_sha256 = "other"
            def __init__(self, count):
                self.count = count
            def __len__(self):
                return self.count
        with self.assertRaisesRegex(ValueError, "SHA"):
            ht.check_bank(FrozenBank(26413), FrozenBank(11808), "frozen")

    def test_budget_failure_retains_last_safe_checkpoint(self):
        c = contract()
        c["budget"]["max_optimizer_steps"] = 1
        with TemporaryDirectory() as tmp, patch.object(ht, "render"):
            root = Path(tmp) / "seed_17"
            with self.assertRaisesRegex(RuntimeError, "步数"):
                ht.train_seed(settings(), TinyBank(), TinyBank(), TinyModel, root, torch.device("cpu"), c)
            self.assertEqual(json.loads((root / "failure.json").read_text())["last_logged_step"], 1)
            self.assertEqual(torch.load(root / "latest.pt", weights_only=True)["progress"]["steps"], 1)
            self.assertFalse((root / "result.json").exists())

    def test_empty_supervision_never_updates_and_keeps_denominator(self):
        class EmptyLabels(TinyBank):
            def labels(self, ids):
                truth, mask = super().labels(ids)
                return np.full_like(truth, np.nan), np.zeros_like(mask)

        data = EmptyLabels()
        with TemporaryDirectory() as tmp, patch.object(ht, "render"), patch.object(torch.optim.AdamW, "step") as step:
            seed_dir = Path(tmp) / "seed_17"
            with self.assertRaisesRegex(ValueError, "已跳过优化"):
                ht.train_seed(settings(), data, TinyBank(), TinyModel, seed_dir, torch.device("cpu"), contract())
            step.assert_not_called()
            skip = json.loads((seed_dir / "无监督批次.json").read_bytes())
            self.assertEqual((skip["optimizer_updates"], skip["valid_future_steps"], len(skip["target_indices"])), (0, 0, 3))
            self.assertEqual(torch.load(seed_dir / "latest.pt", weights_only=True)["progress"]["steps"], 0)

    def test_resume_reproduces_parameters_optimizer_rng_and_export(self):
        bank = TinyBank()
        with TemporaryDirectory() as tmp, patch.object(ht, "render"):
            base = Path(tmp)
            run = lambda name, **opts: ht.train_seed(settings(), bank, bank, TinyModel, base / name,
                                                     torch.device("cpu"), contract(), **opts)
            uninterrupted = run("full")
            paused = run("pause", pause_after_step=3)
            self.assertEqual(paused["status"], "paused")
            latest = base / "pause/latest.pt"
            resumed = run("resumed", resume=latest)
            self.assertEqual(uninterrupted["metrics"], resumed["metrics"])
            self.assertTrue(resumed["checkpoint_reload_equal"])
            self.assertEqual(resumed["metrics"]["replay_sample"]["count"], 3)
            for part in ("model", "optimizer"):
                first = torch.load(base / "full/latest.pt", weights_only=True)[part]
                second = torch.load(base / "resumed/latest.pt", weights_only=True)[part]
                torch.testing.assert_close(first, second, atol=0, rtol=0)
            first_log = list(csv.DictReader((base / "full/step_metrics.csv").read_text().splitlines()))
            second_log = list(csv.DictReader((base / "resumed/step_metrics.csv").read_text().splitlines()))
            self.assertEqual([r["batch_target_indices"] for r in first_log], [r["batch_target_indices"] for r in second_log])
            self.assertEqual([r["loss"] for r in first_log], [r["loss"] for r in second_log])
            with np.load(base / "resumed/validation_predictions.npz") as export:
                truth, mask = bank.labels(np.arange(len(bank)))
                by_agent = [ht.score_target(p, y, m, top_k=2, logits=l)
                            for p, y, m, l in zip(export["predictions"], truth, mask, export["logits"])]
                self.assertAlmostEqual(np.mean([row["ADE_m"] for row in by_agent]), resumed["metrics"]["overall"]["ADE_m"])
            incompatible = {**contract(), "data": "changed"}
            with self.assertRaisesRegex(ValueError, "不兼容"):
                ht.train_seed(settings(), bank, bank, TinyModel, base / "bad", torch.device("cpu"), incompatible, resume=latest)
            # 恢复从未改动原 run，未将恢复后的4步覆盖原3步检查点。
            self.assertEqual(torch.load(latest, weights_only=True)["progress"]["steps"], 3)

    def test_plots_keep_chinese_names_and_hash_raw_csv(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(ht, "render"):
                ht.train_seed(settings(), TinyBank(), TinyBank(), TinyModel, root / "seed_17",
                              torch.device("cpu"), contract())
            gallery = root / "seed_17"
            report = ht.render(gallery)
            self.assertEqual(len(report["assets"]), 6)
            self.assertEqual(report["sources"]["step_metrics.csv"], ht.sha256(gallery / "step_metrics.csv"))
            for entry in report["assets"]:
                self.assertTrue(any("\u3400" <= c <= "\u9fff" for c in entry["path"]))
                self.assertEqual(entry["sha256"], ht.sha256(gallery / "中文图集" / entry["path"]))


if __name__ == "__main__":
    unittest.main()
