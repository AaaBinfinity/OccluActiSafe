import io
import unittest

import numpy as np
import torch

from occluactisafe.evaluation.rc_mechanisms import constant_velocity_batch
from occluactisafe.prediction.rc_selection_inference import RCSelectionInference
from occluactisafe.prediction.rc_stgt import RCSTGT
from scripts.predict_n21_transfer_selection import replay_metrics


class SelectionInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def pair(self, guide_seed=17, different_data=False, swap=False):
        args = dict(historical_steps=50, future_steps=50, num_modes=6, map_features=12, hidden_dim=16,
                    dropout=0., attention_heads=2, ffn_dim=32, temporal_layers=1, spatial_layers=1,
                    neighbor_radius_m=60.)
        endpoints = []
        for arm, seed in (("endpoint_supervision",17), ("velocity_residual",guide_seed)):
            model = RCSTGT(**args, decoder="velocity_residual")
            config = dict(**args, comparison_arm=arm, decoder="velocity_residual", future_dt_s=.1, schedule_kind="constant")
            if arm == "endpoint_supervision":
                config["endpoint_loss_weight"] = .25
            contract = {"data":{"cache_sha256":"other" if different_data and arm == "velocity_residual" else "same"},
                        "recipe":config}
            checkpoint = io.BytesIO()
            torch.save({"format_version":1, "contract":{**contract, "seed":seed}, "model":model.state_dict()}, checkpoint)
            checkpoint.seek(0)
            endpoints.append((checkpoint, {"contract":contract, "config":config}))
        if swap:
            endpoints.reverse()
        return RCSelectionInference.from_checkpoints(*endpoints[0], *endpoints[1], seed=17, device="cpu")

    def history(self):
        data, _, _ = constant_velocity_batch(b=2,n=1,t=50,f=50)
        data["target_origin"] = np.array([[21.75, -13.25], [100., 2.]])
        return data

    def test_original_probability_and_coordinate_order_after_inverse_translation(self):
        pair = self.pair()
        h = self.history()
        out = pair.predict(h)
        with torch.inference_mode():
            candidate = pair.candidate(h)
        original = candidate["pred"][:,0].numpy().astype(np.float64) + h["target_origin"][:,None,None]
        np.testing.assert_array_equal(out.candidate_xy_m, original)
        np.testing.assert_array_equal(out.candidate_probabilities, candidate["weights"][:,0].numpy())
        self.assertTrue(out.prediction_valid.all())
        np.testing.assert_array_equal(out.selected_xy_m, original[np.arange(2),out.selected_index])
        good = replay_metrics(out, original, out.candidate_probabilities, out.selected_index, out.selected_xy_m)
        self.assertEqual(good["status"], "verified")
        wrong = replay_metrics(out, original, out.candidate_probabilities, (out.selected_index+1)%6, out.selected_xy_m)
        self.assertEqual(wrong["status"], "prediction_mismatch")

    def test_invalid_histories_are_not_assigned_a_trajectory(self):
        pair = self.pair()
        history = self.history()
        history["agent_mask"][1,0] = False
        out = pair.predict(history)
        self.assertEqual(out.prediction_valid.tolist(), [True, False])
        self.assertEqual(out.selected_index[1], -1)
        self.assertTrue(np.isnan(out.selected_xy_m[1]).all())
        self.assertTrue((out.candidate_probabilities[1] == 0).all())

    def test_future_or_missing_required_history_is_rejected(self):
        pair = self.pair()
        history = self.history()
        with self.assertRaisesRegex(ValueError, "未来真值"):
            pair.predict({**history, "未来真值":np.ones(1)})
        history.pop("anchor_position")
        with self.assertRaisesRegex(ValueError, "anchor_position"):
            pair.predict(history)

    def test_weight_swaps_cross_seed_and_mismatched_data_cannot_load(self):
        for kw in ({"swap":True}, {"guide_seed":29}, {"different_data":True}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.pair(**kw)
