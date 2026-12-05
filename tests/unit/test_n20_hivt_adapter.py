from types import SimpleNamespace
import unittest

import torch

from occluactisafe.prediction.baselines.hivt_adapter import HiVTAdapter, NoSupervisionError, scene_graph


class HiVTInputTests(unittest.TestCase):
    def setUp(self):
        self.batch = dict(positions=torch.zeros(2,3,4,2), observed=torch.zeros(2,3,4,dtype=torch.bool),
            lane_positions=torch.zeros(2,2,2),lane_vectors=torch.zeros(2,2,2),
            lane_mask=torch.tensor([[1,0],[0,0]],dtype=torch.bool),
            is_intersections=torch.zeros(2,2),turn_directions=torch.tensor([[3,0],[0,0]]),
            traffic_controls=torch.zeros(2,2))
        self.batch["observed"][0,0,[0,1,3]] = True
        self.batch["observed"][0,1,3] = True
        self.batch["observed"][1,0,3] = True
        self.batch["positions"][0,0,3] = torch.tensor([0.,4.])

    def graph(self):
        return scene_graph(self.batch,"cpu",4,SimpleNamespace)

    def test_true_bos_holes_no_cross_scene_edges_and_lane_uturn(self):
        graph, targets, valid = self.graph()
        self.assertEqual(targets.tolist(),[0,2])
        self.assertEqual(valid.tolist(),[True,False])
        self.assertEqual(graph.bos_mask[0].tolist(),[True,False,False,True])
        self.assertEqual(graph.x[0,3].tolist(),[0,0])
        self.assertEqual(graph.edge_index.tolist(),[[0,1],[1,0]])
        self.assertEqual(graph.lane_actor_index.tolist(),[[0,0],[0,1]])
        self.assertEqual(graph.turn_directions.tolist(),[3])
        self.assertAlmostEqual(graph.rotate_angles[0].item(),torch.pi/2,places=6)

    def test_hidden_future_and_unobserved_geometry_invariance(self):
        a, _, _ = self.graph()
        self.batch["future"] = torch.full((2,50,2),1e8)
        self.batch["positions"][~self.batch["observed"]] = float("nan")
        self.batch["lane_positions"][~self.batch["lane_mask"]] = float("nan")
        b, _, _ = self.graph()
        for key in ("x","positions","lane_actor_vectors","padding_mask","rotate_angles","lane_actor_index"):
            torch.testing.assert_close(getattr(a,key),getattr(b,key))

    def test_stationary_two_genuine_measurements_have_valid_zero_heading(self):
        self.batch["observed"][1,0,2] = True
        graph, targets, valid = self.graph()
        self.assertTrue(valid[1].item())
        self.assertEqual(graph.rotate_angles[targets[1]].item(),0.)

    def test_empty_supervision_has_explicit_skip_signal(self):
        out = SimpleNamespace(local_distribution=torch.zeros(2,6,3,4),valid=torch.ones(2,dtype=torch.bool),
                              rotation=torch.eye(2)[None].repeat(2,1,1))
        with self.assertRaises(NoSupervisionError):
            HiVTAdapter.loss(None,out,torch.zeros(2,3,2),torch.zeros(2,3,dtype=torch.bool))
