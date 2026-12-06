import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from occluactisafe.evaluation.rc_mechanisms import constant_velocity_batch
from occluactisafe.prediction import rc_train
from occluactisafe.prediction.losses import multimodal_loss
from occluactisafe.prediction.rc_stgt import RCSTGT, scene_loss


MODEL = dict(historical_steps=4, future_steps=4, num_modes=2, hidden_dim=16, attention_heads=2,
             ffn_dim=32, temporal_layers=1, spatial_layers=1, dropout=0., decoder="velocity_residual")


class SmallScenes:
    def __init__(self):
        batch, truth, _ = constant_velocity_batch(b=7, n=2, t=4, f=4)
        self.batch = {k:v.numpy() for k, v in batch.items()}
        self.origins = np.arange(14).reshape(7, 2) * 1000.
        self.truth = truth[:, 0].numpy() + self.origins[:, None]
        self.keys = [dict(source_file=f"fixture_{i}", group_id="cpu", track_id=str(i), category=0)
                     for i in range(7)]

    def __len__(self):
        return len(self.keys)

    def inputs(self, ids):
        return {**{k:v[ids] for k, v in self.batch.items()}, "target_origin":self.origins[ids]}

    def labels(self, ids):
        return self.truth[ids], np.ones((len(ids), 4), dtype=bool)


def conflicting_winners(n=1):
    # 0号总路程误差低，1号末点更近；末点最近模式的 x 仍有非零偏差。
    trajectories = torch.tensor([[[0., 0.], [0., 0.], [3., 0.]],
                                 [[8., 0.], [8., 0.], [.5, 0.]]])
    pred = trajectories.repeat(n, 1, 1, 1).requires_grad_()
    out = {"pred":pred, "mode_logits":torch.zeros(n, 2, requires_grad=True),
           "prediction_valid":torch.ones(n, dtype=torch.bool)}
    return out, torch.zeros(n, 3, 2), torch.ones(n, 3, dtype=torch.bool)


class EndpointLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_distinct_winners_and_only_endpoint_winner_receives_extra_gradient(self):
        out, truth, mask = conflicting_winners()
        old, legacy = multimodal_loss(out, truth, mask)
        new, terms = multimodal_loss(out, truth, mask, endpoint_weight=.25)
        self.assertEqual(legacy["winner"], [0])
        self.assertEqual(terms["winner"], [0])
        self.assertEqual(terms["endpoint_loss"], .0625)
        torch.testing.assert_close(new, old + .25 * .0625, atol=0., rtol=0.)
        extra_grad, logits_grad = torch.autograd.grad(new - old, (out["pred"], out["mode_logits"]))
        expected = torch.zeros_like(extra_grad)
        expected[0, 1, -1, 0] = .0625
        torch.testing.assert_close(extra_grad, expected, atol=0., rtol=0.)
        self.assertFalse(logits_grad.any())

    def test_zero_weight_matches_legacy_formula_values_and_derivatives(self):
        out, truth, mask = conflicting_winners(2)
        expected = F.smooth_l1_loss(out["pred"][:, 0], truth, reduction="mean", beta=1.)
        expected = expected + F.cross_entropy(out["mode_logits"], torch.zeros(2, dtype=torch.long))
        old, info = multimodal_loss(out, truth, mask)
        same, extra = multimodal_loss(out, truth, mask, endpoint_weight=0.)
        self.assertEqual(info, extra)
        self.assertNotIn("endpoint_loss", extra)
        torch.testing.assert_close(expected, old, rtol=0., atol=0.)
        torch.testing.assert_close(same, old, rtol=0., atol=0.)
        for value in (old, same):
            grads = torch.autograd.grad(value - expected, (out["pred"], out["mode_logits"]), retain_graph=True)
            self.assertTrue(all(not g.any() for g in grads))

    def test_unobserved_final_frame_and_excluded_targets_never_contribute(self):
        out, truth, mask = conflicting_winners(4)
        mask[1, -1] = False
        truth[1, -1] = float("nan")
        out["prediction_valid"][2] = False
        selected = torch.tensor([True, True, True, False])
        truth[2:, -1] = 60.
        loss, terms = multimodal_loss(out, truth, mask, selected, endpoint_weight=.25)
        base, _ = multimodal_loss(out, truth, mask, selected)
        self.assertEqual(terms["valid_targets"], 2)
        self.assertEqual(terms["endpoint_loss"], .0625)
        grad, = torch.autograd.grad(loss-base, out["pred"])
        self.assertFalse(grad[1:].any())
        mask[:, -1] = False
        truth[:, -1] = float("nan")
        loss, terms = multimodal_loss(out, truth, mask, selected, endpoint_weight=.25)
        fallback, _ = multimodal_loss(out, truth, mask, selected)
        self.assertEqual(terms["endpoint_loss"], 0.)
        torch.testing.assert_close(loss, fallback, rtol=0., atol=0.)
        empty, totals = multimodal_loss(out, truth, torch.zeros_like(mask), selected, endpoint_weight=.25)
        self.assertIsNone(empty)
        self.assertEqual(totals["valid_targets"], 0)

    def test_scene_target_and_flattened_scene_use_same_endpoint_mask(self):
        out, truth, mask = conflicting_winners(2)
        scene = {k:v[None] for k, v in out.items()}
        selected = torch.tensor([[True, False]])
        one, _ = scene_loss(scene, truth[:1], mask[:1], selected, endpoint_weight=.25)
        both, terms = scene_loss(scene, truth[None], mask[None], selected, endpoint_weight=.25)
        torch.testing.assert_close(one, both, rtol=0., atol=0.)
        self.assertEqual(terms["endpoint_loss"], .0625)

    def test_actual_model_updates_match_with_unequal_microbatch_tail(self):
        torch.manual_seed(17)
        full, micro = RCSTGT(**MODEL), RCSTGT(**MODEL)
        micro.load_state_dict(full.state_dict())
        bank = SmallScenes()
        stats = []
        for model, size in ((full, 7), (micro, 3)):
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            stats.append(rc_train.optimize_batch(model, scene_loss, optimizer, bank, np.arange(7),
                {"microbatch_size":size, "endpoint_loss_weight":.25, "gradient_clip":1.}, torch.device("cpu")))
        for metric in ("loss", "regression_loss", "classification_loss", "endpoint_loss", "gradient_norm_before_clip"):
            self.assertAlmostEqual(stats[0][metric], stats[1][metric], delta=1e-5)
        self.assertGreater(stats[0]["endpoint_loss"], 0.)
        torch.testing.assert_close(full.state_dict(), micro.state_dict(), atol=5e-7, rtol=2e-6)

    def test_real_training_loop_logs_recomputable_terms_and_rejects_cross_recipe_resume(self):
        options = {**rc_train.comparison_config(rc_train.read_config(),"endpoint_supervision"),
                   **MODEL, "epochs":1, "batch_size":4, "microbatch_size":2}
        contract = {"seed":17, "recipe":{"comparison_arm":"endpoint_supervision", "endpoint_loss_weight":.25},
                    "budget":{"max_wall_seconds":120, "max_optimizer_steps":4, "max_gpu_allocator_mib":12288,
                              "max_host_working_set_mib":8192}}
        expected = []
        def audited(output, truth, mask, *, endpoint_weight):
            # 使用未进入 autograd 的独立计算，从实际微批的原始多模态末点复算。
            diff = (output["pred"][:, 0, :, -1].detach() - truth[:, None, -1]).abs()
            modes = diff.square().sum(-1).argmin(-1)
            error = diff[torch.arange(len(truth)), modes]
            value = torch.where(error < 1., .5*error.square(), error-.5).mean().item()
            expected.append((len(truth), value))
            return scene_loss(output, truth, mask, endpoint_weight=endpoint_weight)
        dataset = SmallScenes()
        with TemporaryDirectory() as tmp, patch.object(rc_train, "plots"):
            root = Path(tmp)
            def run(name, settings, frozen, **args):
                return rc_train.train_seed(settings, dataset, dataset, lambda:RCSTGT(**MODEL), audited,
                                           root/name, torch.device("cpu"), frozen, **args)
            paused = run("pause", options, contract, pause_after_step=1)
            self.assertEqual(paused["steps"], 1)
            previous = root/"pause"/"latest.pt"
            with self.assertRaisesRegex(ValueError, "不兼容"):
                run("wrong", {k:v for k, v in options.items() if k != "endpoint_loss_weight"},
                    {**contract,"recipe":{"comparison_arm":"velocity_residual"}}, resume=previous)
            final = run("resume", options, contract, resume=previous)
            self.assertEqual(final["steps"], 2)
            with (root/"resume"/"step_metrics.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["target_count"]) for r in rows], [4, 3])
            self.assertEqual([n for n, _ in expected], [2, 2, 2, 1])
            for r, parts in zip(rows, (expected[:2], expected[2:])):
                endpoint = sum(n*v for n,v in parts)/int(r["target_count"])
                self.assertAlmostEqual(float(r["endpoint_loss"]), endpoint, places=6)
                combined = float(r["regression_loss"])+float(r["classification_loss"])+.25*endpoint
                self.assertAlmostEqual(float(r["loss"]), combined, places=6)
