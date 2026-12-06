import unittest

import torch

from occluactisafe.evaluation.rc_mechanisms import check_mechanisms, constant_velocity_batch
from occluactisafe.prediction.rc_stgt import RCSTGT, scene_loss


class MotionDecoderTests(unittest.TestCase):
    shape = dict(historical_steps=4, future_steps=3, num_modes=2, hidden_dim=16,
                 attention_heads=2, ffn_dim=32, temporal_layers=1, spatial_layers=1, dropout=0.)

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.batch, _, _ = constant_velocity_batch(b=1, n=3, t=4, f=3)
        self.batch["anchor_position"][0, 0] = torch.tensor([7., -3.])

    def model(self, **kwargs):
        return RCSTGT(**self.shape, **kwargs).eval()

    def test_each_candidate_passes_original_rc_mechanisms(self):
        for decoder in ("incremental", "velocity_residual"):
            with self.subTest(decoder=decoder), torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                model = RCSTGT(historical_steps=20, future_steps=40, dropout=0., decoder=decoder)
                checks = check_mechanisms(model)
                self.assertEqual(checks["shapes"]["pred"], [2, 3, 6, 40, 2])
                self.assertEqual(checks["loss"]["valid_targets"], 3)
                self.assertEqual(checks["loss"]["winner"], 2)

    def test_masked_horizon_only_backpropagates_to_preceding_increments(self):
        for decoder in ("incremental", "velocity_residual"):
            with self.subTest(decoder=decoder):
                model = self.model(decoder=decoder)
                captured = []
                def capture_head(module, args, output):
                    output.retain_grad()
                    captured.append(output)
                hook = model.displacement.register_forward_hook(capture_head)
                try:
                    output = model(self.batch)
                finally:
                    hook.remove()
                # 仅中间时刻有监督。所有候选在两个坐标上均低于真值，以免梯度方向抵消。
                truth = torch.full((1, 3, 2), float("nan"))
                truth[:, 1] = output["pred"][:, 0, :, 1].detach().amax(dim=1) + 10.
                mask = torch.tensor([[False, True, False]])
                loss, info = scene_loss(output, truth, mask)
                loss.backward()
                gradient = captured[0].grad.reshape_as(output["pred"])
                self.assertTrue(torch.isfinite(gradient).all())
                winner = info["winner"][0]
                selected_grad = gradient[0, 0, winner]
                self.assertTrue((selected_grad[0] < 0.).all())
                torch.testing.assert_close(selected_grad[0], selected_grad[1], rtol=0, atol=0)
                self.assertFalse(gradient[..., 2, :].any())
                self.assertFalse(gradient[:, 1:].any())
                self.assertFalse(gradient[0, 0, 1 - winner].any())

    @torch.no_grad()
    def test_default_reproduces_original_head_and_accepts_legacy_state(self):
        model = self.model()
        raw = []
        handle = model.displacement.register_forward_hook(lambda module, args, output: raw.append(output))
        try:
            output = model(self.batch)
        finally:
            handle.remove()
        delta = raw[0].reshape_as(output["pred"])
        expected = torch.where(output["prediction_valid"][:, :, None, None, None],
                               self.batch["anchor_position"][:, :, None, None, :] + delta, 0.)
        torch.testing.assert_close(output["pred"], expected, rtol=0, atol=0)
        for decoder in ("direct", "incremental", "velocity_residual"):
            with self.subTest(decoder=decoder):
                restored = self.model(decoder=decoder)
                restored.load_state_dict(model.state_dict(), strict=True)
                other = restored(self.batch)
                for key in ("mode_logits", "weights", "prediction_valid"):
                    torch.testing.assert_close(output[key], other[key], rtol=0, atol=0)
                if decoder == "direct":
                    torch.testing.assert_close(other["pred"], expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_incremental_adds_each_predicted_displacement_in_time_order(self):
        model = self.model(decoder="incremental", future_dt_s=.25)
        model.displacement[-1].weight.zero_()
        model.displacement[-1].bias.copy_(torch.tensor([1., -2., 4., 3., -8., 2.]))
        output = model(self.batch)
        expected = torch.tensor([[8., -5.], [12., -2.], [4., 0.]])
        torch.testing.assert_close(output["pred"][0, 0], expected.expand(2, -1, -1), rtol=0, atol=0)
        self.assertFalse(output["pred"][0, 2].any())

    @torch.no_grad()
    def test_velocity_in_meters_per_second_never_uses_masked_or_future_values(self):
        model = self.model(decoder="velocity_residual", future_dt_s=.25)
        model.displacement[-1].weight.zero_()
        model.displacement[-1].bias.fill_(1.)
        self.batch["anchor_velocity"][0, 0] = torch.tensor([2., -4.])
        self.batch["anchor_velocity_known"][0, 1] = False
        # 第三个槽没有历史，即使外部误标已知也不得产生轨迹。
        self.batch["anchor_velocity_known"][0, 2] = True
        output = model(self.batch)
        expected = torch.tensor([[8.5, -3.], [10., -3.], [11.5, -3.]])
        torch.testing.assert_close(output["pred"][0, 0], expected.expand(2, -1, -1), rtol=0, atol=0)
        increments = torch.tensor([[1., 1.], [2., 2.], [3., 3.]])
        fallback = self.batch["anchor_position"][0, 1] + increments
        torch.testing.assert_close(output["pred"][0, 1], fallback.expand(2, -1, -1))
        self.assertFalse(output["prediction_valid"][0, 2])
        self.assertFalse(output["pred"][0, 2].any())
        self.batch["anchor_velocity"][0, 1:] = float("nan")
        self.batch["Y_future"] = torch.full((1, 3, 3, 2), float("nan"))
        polluted = model(self.batch)
        for key in ("pred", "mode_logits", "weights", "prediction_valid"):
            torch.testing.assert_close(polluted[key], output[key], rtol=0, atol=0)

    def test_invalid_decoder_and_step_duration(self):
        with self.assertRaisesRegex(ValueError, "解码"):
            self.model(decoder="other")
        for dt in (0., -.1, float("nan"), float("inf"), True):
            with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "秒数"):
                self.model(future_dt_s=dt)
