import json
import unittest

import numpy as np

from occluactisafe.evaluation.hivt_result_audit import ERRORS, audit_updates, mode_metrics, selection
from occluactisafe.evaluation.prediction_metrics import score_target


class HiVTFrozenResultTests(unittest.TestCase):
    def test_independent_metrics_match_n05_and_keep_mode_ties(self):
        rng = np.random.default_rng(7)
        p, y = rng.normal(size=(8,6,50,2)), rng.normal(size=(8,50,2))
        logits = np.zeros((8,6))
        logits[:,2] = 999
        logits[:,4] = 999
        metrics, probs = mode_metrics(p, logits, y)
        self.assertTrue(np.isfinite(probs).all())
        np.testing.assert_allclose(probs.sum(axis=1),1)
        for i in range(8):
            native = score_target(p[i], y[i], np.ones(50,bool), top_k=6, logits=logits[i])
            for key in (*ERRORS,"miss"):
                self.assertAlmostEqual(float(metrics[key][i]), float(native[key]), places=12)

    def test_inclusive_two_meter_boundary_and_one_prediction_missing(self):
        truth = np.zeros((2,50,2))
        pred = np.zeros((2,6,50,2))
        pred[:,:,:,-1] = 2.
        pred[1,:,:,-1] = 2.001
        metrics,_ = mode_metrics(pred,np.zeros((2,6)),truth)
        self.assertEqual(metrics["miss"].tolist(),[False,True])
        pred[0,4,10] = np.nan
        with self.assertRaises(ValueError):
            mode_metrics(pred,np.zeros((2,6)),truth)

    def test_case_choice_has_shared_first_and_keeps_absent_failure_empty(self):
        cats = np.array([0,2,0,1,2])
        tags = selection(cats, np.array([False,True,True,False,False]))
        self.assertEqual(set(tags),{0,1,2,3})
        self.assertEqual(len(tags[1]),2)
        self.assertEqual(tags[3],["该类原序首例"])

    def test_duplicate_train_exposure_detected_at_equal_budget(self):
        seed, n, batch, epochs = 17, 5, 3, 2
        budget = {"max_host_working_set_mib":50,"max_gpu_allocator_mib":20,"max_wall_seconds":100}
        rows = []
        for e in range(epochs):
            ordered = np.random.default_rng(seed+e).permutation(n)
            for i, ids in enumerate((ordered[:3],ordered[3:])):
                rows.append({"global_step": str(len(rows)+1), "epoch":str(e+1),"batch_index": str(i+1),
                             "target_count": str(len(ids)), "batch_target_indices":json.dumps(ids.tolist()),
                             "learning_rate":".001","step_seconds":".1","elapsed_seconds":str(len(rows)+1),
                             "host_working_set_mib":"12","gpu_reserved_mib":"2","gpu_allocated_mib":"1"})
        receipt = audit_updates(rows,seed,n,epochs,batch,.001,budget)
        self.assertEqual(receipt["target_exposures"],10)
        self.assertEqual(receipt["optimizer_steps"],4)
        self.assertEqual(receipt["final_batch_count"],2)
        rows[-1]["batch_target_indices"] = "[0,0]"
        with self.assertRaises(ValueError):
            audit_updates(rows,seed,n,epochs,batch,.001,budget)
