import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import score_n21_transfer_selection as study


class TransferSelectionTests(unittest.TestCase):
    def setUp(self):
        self.ep=np.zeros((2,6,50,2))
        self.vp=np.zeros_like(self.ep)
        self.ep[...,0]=np.array((0.,5.,10.,15.,20.,25.))[None,:,None]
        self.vp[...,0]=self.ep[...,0]+.2
        self.el=np.array([[0.,1.,2.,3.,4.,5.]]*2)
        self.vl=np.array([[0.,0.,0.,4.,0.,0.],[0.,0.,2.,1.,0.,0.]])

    def test_only_same_target_velocity_top_and_all_50_points_determine_distance(self):
        x=study.select(self.ep,self.el,self.vp,self.vl)
        np.testing.assert_array_equal(x["chosen"],[3,2])
        np.testing.assert_array_equal(x["selected_xy_m"],self.ep[[0,1],[3,2]])
        self.ep[0,4,-1]=self.vp[0,3,-1]
        self.ep[0,3,-1,0]+=.5
        self.assertEqual(study.select(self.ep,self.el,self.vp,self.vl)["chosen"][0],3)
        self.assertEqual(study.select(self.ep[::-1],self.el[::-1],self.vp[::-1],self.vl[::-1])["chosen"].tolist(),[2,3])

    def test_exact_ties_use_endpoint_logits_then_lowest_index(self):
        self.ep[:]=0.
        self.el[:]=[0.,3.,3.,0.,0.,0.]
        self.assertEqual(study.select(self.ep,self.el,self.vp,self.vl)["chosen"].tolist(),[1,1])
        self.el[:,2]=4.
        self.assertEqual(study.select(self.ep,self.el,self.vp,self.vl)["chosen"].tolist(),[2,2])
        self.ep[:,4,:,0]=1e-10
        self.assertEqual(study.select(self.ep,self.el,self.vp,self.vl)["chosen"].tolist(),[4,4])

    def test_malformed_predictions_and_incomplete_selection_receipt_are_rejected(self):
        with self.assertRaises(ValueError):
            study.select(self.ep[:,:,:49],self.el,self.vp,self.vl)
        self.el[0,0]=np.nan
        with self.assertRaises(ValueError):
            study.select(self.ep,self.el,self.vp,self.vl)
        incomplete={"status":"frozen_before_future","sets":[{"seed":17},{"seed":43}]}
        with (patch.object(study,"verified"),patch.object(study,"read",return_value=incomplete),
              patch.object(study,"reference") as labels):
            with self.assertRaisesRegex(ValueError,"未全部封存"):
                study.evaluate(Path("h"),Path("out"),"bad")
            labels.assert_not_called()

    def test_gate_requires_both_strict_gains_and_ade_nonincrease(self):
        old={"target_seed_pairs":35424,"FDE_m":7.,"misses":100,"ADE_m":2.5}
        new=dict(old,FDE_m=6.,misses=99)
        self.assertTrue(study.verdict(new,old)["additional_single_trajectory_candidate"])
        for change in ({"FDE_m":7.},{"misses":100},{"ADE_m":np.nextafter(2.5,np.inf)}):
            self.assertFalse(study.verdict({**new,**change},old)["additional_single_trajectory_candidate"])

    def test_two_metre_boundary_and_paired_gain_loss_are_kept_separate(self):
        truth=np.zeros((3,50,2))
        a=truth.copy(); a[...,0]=np.array([2.,2.1,1.])[:,None]
        b=truth.copy(); b[...,0]=np.array([2.1,2.,1.])[:,None]
        x=study.paired_summary(study.errors(a,truth),study.errors(b,truth),np.ones(3,bool))
        self.assertEqual((x["recovered"],x["newly_missed"],x["both_hit"],x["both_missed"]),(1,1,1,0))
        self.assertEqual([x["FDE_m"][k] for k in ("lower","equal","higher")],[1,1,1])
