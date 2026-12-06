import unittest

import torch

from occluactisafe.evaluation.rc_mechanisms import constant_velocity_batch
from occluactisafe.experiments.prediction_ablation import ARMS, make_variant
from occluactisafe.prediction.rc_stgt import RCSTGT


class PredictionAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.batch, _, _ = constant_velocity_batch()

    def network(self, arm):
        torch.manual_seed(17)
        return make_variant(arm, historical_steps=20, future_steps=40, dropout=0.).eval()

    @torch.no_grad()
    def test_seed_initialization_full_outputs_and_shared_tensors(self):
        torch.manual_seed(17)
        base = RCSTGT(historical_steps=20, future_steps=40, dropout=0.).eval()
        rng = torch.get_rng_state()
        truth = base(self.batch, return_diagnostics=True)
        for arm in ("full", *ARMS):
            with self.subTest(arm=arm):
                model = self.network(arm)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for name, tensor in model.state_dict().items():
                    self.assertTrue(torch.equal(tensor, base.state_dict()[name]), name)
                out = model(self.batch, return_diagnostics=True)
                for key in ("pred", "mode_logits", "weights", "prediction_valid"):
                    self.assertEqual(out[key].shape, truth[key].shape)
                    self.assertTrue(torch.isfinite(out[key]).all())
                if arm == "full":
                    self.assertIs(type(model), RCSTGT)
                    for key in truth:
                        torch.testing.assert_close(out[key], truth[key], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.network("unknown")

    @torch.no_grad()
    def test_vehicle_only_eliminates_roadside_values_and_roadside_only_actor(self):
        b = self.batch
        b["state_mask"][:, 1, :, 0] = False
        b["observed_mask"][:, 1, :, 0] = False
        b["feature_mask"][:, 1, :, 0, :] = False
        original_mask = b["state_mask"].clone()
        model = self.network("vehicle_only")
        out = model(b, True)
        x = b["features"].clone()
        x[..., 1, :] = float("nan")
        next_out = model({**b, "features":x}, True)
        self.assertFalse(out["gate_weight"][..., 1].any())
        self.assertFalse(out["prediction_valid"][:, 1].any())
        self.assertTrue(self.network("full")(b)["prediction_valid"][:, 1].all())
        self.assertTrue(torch.equal(original_mask, b["state_mask"]))
        torch.testing.assert_close(out["pred"], next_out["pred"], rtol=0, atol=0)

    @torch.no_grad()
    def test_equal_gate_one_two_missing_and_age_penalty(self):
        b = self.batch
        b["state_mask"][:, 0, :4, 1] = False
        b["age_sec"][..., 1] = 1.
        model = self.network("equal_gate")
        out = model(b, True)
        weight = out["gate_weight"][0]
        torch.testing.assert_close(weight[0, 0], torch.tensor([1., 0.]), rtol=0, atol=0)
        torch.testing.assert_close(weight[0, 8], torch.tensor([.5, .5]), rtol=0, atol=0)
        self.assertFalse(weight[-1].any())
        self.assertLess(float(self.network("full")(b, True)["gate_weight"][0, 0, 8, 1]), .01)
        self.assertFalse(any("fusion.gate" in n or n.endswith("age_penalty") for n in model.state_dict()))

    @torch.no_grad()
    def test_no_age_removes_source_feature_clock_and_edge_clock(self):
        model = self.network("no_age")
        out = model(self.batch, True)
        b = {k: v.clone() for k, v in self.batch.items()}
        b["features"][..., 8] = 500.
        b["age_sec"][..., 1] = 5.
        b["anchor_age"][:, 0] = 30.
        b["anchor_age_known"][:] = True
        b["feature_mask"][..., 8] = True
        after = model(b, True)
        for key in ("pred", "gate_weight", "edge_features"):
            torch.testing.assert_close(out[key], after[key], rtol=0, atol=0)
        self.assertFalse(after["edge_features"][..., [7, 14]].any())
        full = self.network("full")
        self.assertGreater(float((full(b)["pred"]-full(self.batch)["pred"]).abs().max()), 1e-5)

    @torch.no_grad()
    def test_no_relation_bias_retains_adjacency_and_query_key_attention(self):
        b=self.batch
        b["anchor_position"][:, 1, 0] += 90.
        b["conflict"][:, 0, 1] = True
        b["conflict_known"][:, 0, 1] = True
        model = self.network("no_relation_bias")
        base = self.network("full")
        out = model(b, True)
        self.assertTrue(out["adjacency"][:, 0, 1].all())
        self.assertTrue(torch.equal(out["adjacency"], base(b, True)["adjacency"]))
        self.assertEqual(len(model.spatial), 2)
        for layer in model.spatial:
            self.assertFalse(layer.bias(out["edge_features"]).any())
            self.assertGreater(layer.q.weight.numel(), 0)
        # 换邻车航向只改变边属性，不改变邻接或节点输入。
        turn = {**b, "anchor_heading": b["anchor_heading"]+torch.tensor([[0.,1.,0.]])}
        torch.testing.assert_close(out["pred"], model(turn)["pred"], rtol=0, atol=0)
        self.assertGreater(float((base(b)["pred"]-base(turn)["pred"]).abs().max()), 1e-6)

    @torch.no_grad()
    def test_no_spatial_isolates_neighbor_but_keeps_map(self):
        model = self.network("no_spatial")
        self.assertEqual(len(model.spatial), 0)
        b = self.batch
        before = model(b)["pred"][:, 0]
        x = b["features"].clone()
        x[:, 1] += 20.
        torch.testing.assert_close(before, model({**b, "features":x})["pred"][:,0], rtol=0, atol=0)
        lanes = b["lane_vectors"]+20.
        self.assertGreater(float((before-model({**b,"lane_vectors":lanes})["pred"][:,0]).abs().max()), 1e-5)

    @torch.no_grad()
    def test_no_map_removes_tokens_and_map_derived_graph_relations(self):
        model = self.network("no_map")
        b = self.batch
        b["anchor_position"][:,1,0] += 90.
        before = model(b, True)
        changed = {**b, "lane_vectors":b["lane_vectors"]+1000.,
            **{k:torch.ones_like(b[k]) for k in ("same_lane","conflict","same_lane_known","conflict_known")}}
        after = model(changed, True)
        for key in ("pred","mode_logits","adjacency","edge_features"):
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
        self.assertFalse(after["adjacency"][:,0,1].any())
        self.assertFalse(after["lane_valid"].any())
        self.assertFalse(after["edge_features"][...,8:12].any())
        self.assertEqual(sum(p.numel() for module in (model.map,model.cross) for p in module.parameters()), 0)
