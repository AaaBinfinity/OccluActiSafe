import unittest

import torch

from occluactisafe.evaluation.rc_mechanisms import check_mechanisms, constant_velocity_batch
from occluactisafe.prediction.rc_stgt import RCSTGT, scene_loss


class RCSTGTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads=torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(17)
        self.model=RCSTGT(historical_steps=20,future_steps=40,dropout=0)

    def test_full_masks_graph_permutation_and_winner(self):
        result=check_mechanisms(self.model)
        self.assertEqual(result["shapes"]["pred"],[2,3,6,40,2])
        self.assertEqual(result["loss"]["winner"],2)

    def test_single_target_scene_loss_equals_explicit_target_mask(self):
        data,truth,mask=constant_velocity_batch()
        out=self.model(data)
        selected=torch.zeros_like(data["agent_mask"])
        selected[:,0]=True
        single=scene_loss(out,truth[:,0],mask[:,0])[0]
        all_targets=scene_loss(out,truth,mask,selected)[0]
        torch.testing.assert_close(single,all_targets)

    def test_invalid_history_clock_and_usable_nan_are_rejected(self):
        data,_,_=constant_velocity_batch()
        data["history_times"][0,-1]=.1
        with self.assertRaisesRegex(ValueError,"历史时刻"):
            self.model(data)
        data,_,_=constant_velocity_batch()
        data["features"][0,0,0,0,0]=float("nan")
        with self.assertRaisesRegex(ValueError,"非有限"):
            self.model(data)

    def test_actual_tfd_horizon_and_empty_polylines(self):
        m=RCSTGT(historical_steps=50,future_steps=50).eval()
        data,_,_=constant_velocity_batch(b=1,n=1,t=50,f=50)
        data["lane_vectors"]=torch.empty(1,0,2,12)
        data["lane_mask"]=torch.empty(1,0,2,dtype=torch.bool)
        with torch.no_grad():
            out=m(data)
        self.assertEqual(out["pred"].shape,(1,1,6,50,2))
        self.assertTrue(torch.isfinite(out["pred"]).all())

    def test_unavailable_edge_values_ignored_with_true_padding(self):
        data,_,_=constant_velocity_batch()
        data["anchor_velocity_known"].zero_()
        data["anchor_heading_known"].zero_()
        m=self.model.eval()
        with torch.no_grad():
            clean=m(data)
            data["anchor_velocity"].fill_(float("nan"))
            data["anchor_heading"].fill_(float("nan"))
            data["anchor_position"][:,-1]=float("nan")
            polluted=m(data)
        torch.testing.assert_close(clean["pred"],polluted["pred"])
