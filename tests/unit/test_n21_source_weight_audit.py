import io
import unittest

import numpy as np
import torch

from occluactisafe.evaluation.rc_mechanisms import constant_velocity_batch
from occluactisafe.prediction.rc_inference import load_rc_for_inference
from occluactisafe.prediction.rc_stgt import RCSTGT
from scripts.audit_n21_source_weights import select_cases


class SourceWeightExamples(unittest.TestCase):
    def test_selects_only_target_position_bit_in_frozen_order(self):
        bits = np.zeros((6, 2, 3, 2), dtype=np.uint8)
        bits[:, 1] = 255
        bits[1, 0, :, 0] = 1
        bits[1, 0, :, 1] = 254
        bits[2, 0, 0] = 1
        bits[3:5, 0, :, 0] = 1
        self.assertEqual(select_cases(bits), {"仅车端": {"first": 1, "count": 3},
                                             "车路双源": {"first": 2, "count": 1}})

    def test_keeps_absent_examples_absent(self):
        bits = np.zeros((3, 1, 2, 2), dtype=np.uint8)
        for result in select_cases(bits).values():
            self.assertEqual(result, {"first": None, "count": 0})


class SourceWeightCheckpointTests(unittest.TestCase):
    settings = dict(historical_steps=4, future_steps=3, num_modes=2, hidden_dim=16,
                    attention_heads=2, ffn_dim=32, temporal_layers=1, spatial_layers=1,
                    dropout=0., map_features=12, neighbor_radius_m=60.)

    def setUp(self):
        model = RCSTGT(**self.settings)
        with torch.no_grad():
            model.displacement[-1].weight.zero_()
            model.displacement[-1].bias.fill_(1.)
        self.weights = model.state_dict()

    def restore(self, extra=None, *, config_patch=None, contract_patch=None, seed=17, version=1):
        recipe = {**self.settings, **(extra or {})}
        manifest = {"config": {**recipe, **(config_patch or {})}, "contract": {"recipe": recipe}}
        payload = {"format_version": version, "model": self.weights,
                   "contract": {**manifest["contract"], "seed": 17, **(contract_patch or {})}}
        checkpoint = io.BytesIO()
        torch.save(payload, checkpoint)
        checkpoint.seek(0)
        return load_rc_for_inference(checkpoint, manifest, seed=seed)

    @torch.inference_mode()
    def test_one_state_dict_replays_four_distinct_training_recipes(self):
        data, _, _ = constant_velocity_batch(b=1, n=1, t=4, f=3)
        data["anchor_velocity"][0, 0] = torch.tensor([10., -10.])
        base = torch.ones(3, 2)
        stairs = torch.arange(1, 4)[:, None] * base
        for arm, decoder, expected in (
                (None, "direct", base), ("constant_lr", "direct", base),
                ("incremental", "incremental", stairs),
                ("velocity_residual", "velocity_residual", stairs * torch.tensor([2., 0.]))):
            with self.subTest(arm=arm):
                extra = None if arm is None else dict(comparison_arm=arm, decoder=decoder,
                                                      future_dt_s=.1, schedule_kind="constant")
                model = self.restore(extra)
                self.assertEqual((model.training, model.decoder, model.future_dt_s), (False, decoder, .1))
                torch.testing.assert_close(model(data)["pred"][0, 0], expected.expand(2, -1, -1), rtol=0, atol=0)

    def test_rejects_ambiguous_and_contradictory_recipes(self):
        extra = dict(comparison_arm="incremental", decoder="incremental", future_dt_s=.1, schedule_kind="constant")
        for key, value in (("comparison_arm", "constant_lr"), ("decoder", "direct"),
                           ("future_dt_s", .2), ("schedule_kind", "cosine")):
            with self.subTest(field=key):
                with self.assertRaisesRegex(ValueError, key):
                    self.restore(extra, config_patch={key: value})
                with self.assertRaisesRegex(ValueError, key):
                    self.restore({k: v for k, v in extra.items() if k != key})
                with self.assertRaises(ValueError):
                    self.restore({**extra, key: value})
        with self.assertRaisesRegex(ValueError, "契约"):
            self.restore(extra, contract_patch={"recipe": {**self.settings, **extra, "decoder": "direct"}})
        with self.assertRaisesRegex(ValueError, "hidden_dim"):
            self.restore(config_patch={"hidden_dim": 32})
        with self.assertRaisesRegex(ValueError, "种子"):
            self.restore(seed=29)
        with self.assertRaisesRegex(ValueError, "版本"):
            self.restore(version=2)
