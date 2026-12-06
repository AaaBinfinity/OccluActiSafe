import io
import unittest
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from scripts import score_n21_target_frame as audit
from occluactisafe.evaluation.rc_mechanisms import constant_velocity_batch
from occluactisafe.prediction import rc_train
from occluactisafe.prediction.rc_inference import load_rc_for_inference
from occluactisafe.prediction.rc_stgt import RCSTGT


class LearnedSteps(nn.Module):
    """每一步输出同一组已知纵/左残差，测完整解码路径与其梯度。"""
    def __init__(self):
        super().__init__()
        self.values = nn.Parameter(torch.tensor([[2., 3.], [2., 3.], [2., 3.]]))

    def forward(self, hidden):
        return self.values.flatten().expand(*hidden.shape[:-1], -1)


class TargetFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def model(self, arm=audit.ARM):
        torch.manual_seed(17)
        model = RCSTGT(historical_steps=4, future_steps=3, num_modes=2, hidden_dim=16, attention_heads=2,
                       temporal_layers=1, spatial_layers=1, ffn_dim=32, dropout=0., decoder=arm).eval()
        model.displacement = LearnedSteps()
        return model

    def test_known_velocities_rotate_only_the_residual_inside_forward(self):
        model = self.model()
        b, _, _ = constant_velocity_batch(b=4, n=1, t=4, f=3)
        b["anchor_velocity"][:,0] = torch.tensor([[0.,2.], [-2.,0.], [0.,1.], [0.,.5]])
        with torch.inference_mode():
            out = model(b)
            old = self.model("velocity_residual")(b)
        # 前两种含原场景坐标中的 v·dt；第三行为阈值边界，第四行为低速原轴回退。
        steps = torch.tensor([[-3.,2.2], [-2.2,-3.], [-3.,2.1], [2.,3.05]])
        time = torch.tensor([1.,2.,3.])[None,None,:,None]
        expected = b["anchor_position"][:,0,None,None] + steps[:,None,None] * time
        torch.testing.assert_close(out["pred"][:,0], expected.expand(4,2,3,2), rtol=0, atol=1e-6)
        old_steps = torch.tensor([2.,3.]) + b["anchor_velocity"][:,0]*.1
        exp_old = b["anchor_position"][:,0,None,None] + old_steps[:,None,None] * time
        torch.testing.assert_close(old["pred"][:,0], exp_old.expand(4,2,3,2), rtol=0, atol=1e-6)
        torch.testing.assert_close(old["mode_logits"], out["mode_logits"], atol=0, rtol=0)

    def test_unknown_velocity_ignores_value_and_future_and_preserves_old_result(self):
        b, _, _ = constant_velocity_batch(b=1, n=1, t=4, f=3)
        b["anchor_velocity_known"].zero_()
        model, old = self.model(), self.model("velocity_residual")
        with torch.inference_mode():
            wanted = old(b)
            b["anchor_velocity"].fill_(float("nan"))
            b["Y_future"] = torch.full((1,1,3,2), float("nan"))
            got = model(b)
        for k in ("pred","mode_logits","weights","prediction_valid"):
            torch.testing.assert_close(got[k], wanted[k], atol=0, rtol=0)

    def test_rotation_backpropagates_longitudinal_and_left_gradients(self):
        b, _, _ = constant_velocity_batch(b=1, n=1, t=4, f=3)
        b["anchor_velocity"][:] = torch.tensor([0.,2.])
        model = self.model()
        end = model(b)["pred"][0,0,0,-1]
        (end[0] + 2 * end[1]).backward()
        torch.testing.assert_close(model.displacement.values.grad, torch.tensor([[2.,-1.]]*3), rtol=0, atol=0)

    def test_only_coordinate_options_vary_in_training_recipe(self):
        base = rc_train.read_config()
        old = rc_train.comparison_config(base, audit.BASE)
        candidate = rc_train.comparison_config(base, audit.ARM)
        self.assertEqual(candidate, {**old, "decoder":audit.ARM, "comparison_arm":audit.ARM,
                                    "target_frame_min_speed_mps":1.})
        self.assertNotIn("target_frame_min_speed_mps", old)
        self.assertEqual(old["endpoint_loss_weight"], .25)
        a = {"contract":{"recipe":old, "budget":{}, "data":{}}}
        c = {"contract":{"recipe":candidate, "budget":{}, "data":{}}, "config":candidate}
        audit.verify_recipe(c,a)
        for k,v in (("endpoint_loss_weight",0.),("target_frame_min_speed_mps", .999),("decoder","direct")):
            mutated = deepcopy(c)
            mutated["contract"]["recipe"][k] = mutated["config"][k] = v
            with self.assertRaises(ValueError):
                audit.verify_recipe(mutated,a)

    def test_checkpoint_loader_restores_specific_frame_and_rejects_wrong_threshold(self):
        options = dict(historical_steps=4, future_steps=3, num_modes=2, hidden_dim=16, attention_heads=2,
                       temporal_layers=1, spatial_layers=1, ffn_dim=32, dropout=0., map_features=12, neighbor_radius_m=60.)
        source = RCSTGT(**options, decoder=audit.ARM).eval()
        cfg = {**rc_train.comparison_config(rc_train.read_config(), audit.ARM), **options}
        def restore(settings):
            manifest = {"config": settings, "contract": {"recipe": settings}}
            file = io.BytesIO()
            torch.save({"format_version": 1, "contract": {**manifest["contract"], "seed": 29},
                        "model": source.state_dict()}, file)
            file.seek(0)
            return load_rc_for_inference(file, manifest, seed=29)
        batch, _, _ = constant_velocity_batch(b=1, n=1, t=4, f=3)
        batch["anchor_velocity"][:] = torch.tensor([0., 1.])
        with torch.inference_mode():
            torch.testing.assert_close(restore(cfg)(batch)["pred"], source(batch)["pred"], rtol=0, atol=0)
        for bad in ({**cfg, "target_frame_min_speed_mps": .5}, {**cfg, "endpoint_loss_weight": .5},
                    {**cfg, "decoder": "velocity_residual"}):
            with self.assertRaises(ValueError):
                restore(bad)

    def test_gate_uses_strict_miss_counts_and_unrounded_four_nonincreases(self):
        ref = {"targets_per_seed":11808, "target_seed_pairs":35424, "oracle_misses":100, "top1_misses":200,
               "minADE_m":{"mean":1.2}, "minFDE_m":{"mean":3.}, "FDE_m":{"mean":7.}}
        candidate = dict(ref, oracle_misses=99)
        self.assertTrue(audit.decision(candidate, ref)["replace_endpoint_supervision_for_TFD_development"])
        changes = (("oracle_misses",100), ("top1_misses",201),
                   *((k,{"mean":np.nextafter(ref[k]["mean"], np.inf)}) for k in ("minADE_m","minFDE_m","FDE_m")))
        for k,v in changes:
            with self.subTest(k=k):
                check = audit.decision({**candidate,k:v}, ref)
                self.assertFalse(check["replace_endpoint_supervision_for_TFD_development"])
                self.assertEqual(sum(check["checks"].values()),4)

    def test_endpoint_two_metres_and_two_scopes_have_independent_denominators(self):
        a = np.array([2., 3., 1.])
        v = {**{k:a for k in audit.ERRORS}, "miss":np.array([False,False,True])}
        part = audit.summarize(v, np.array([True,True,False]))
        self.assertEqual((part["targets"],part["oracle_misses"],part["top1_misses"]), (2,0,1))
        v["FDE_m"] = np.array([2., 2., 3.])
        changed=audit.summarize(v,np.ones(3,bool))
        self.assertEqual((changed["targets"],changed["oracle_misses"],changed["top1_misses"]), (3,1,1))
        with self.assertRaises(ValueError):
            audit.across_seeds([dict(part,seed=17),dict(changed,seed=29),dict(part,seed=43)])
