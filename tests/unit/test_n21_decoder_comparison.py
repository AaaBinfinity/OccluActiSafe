"""开发阶段新增解码器对照的配对、时间戳与漏判留证。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.audit_n21_decoder_comparison import (METRICS, candidate_rows, compare_groups, failure_ids,
                                                  publish, relocated)


class DecoderComparisonTest(unittest.TestCase):
    def test_same_seed_group_difference_and_deterministic_reference(self):
        def group(values, deterministic=False):
            stats = {k: {"raw": values, "mean": sum(values) / len(values)} for k in METRICS}
            stats.update(validation_targets_per_seed=22, independent_seeds=0 if deterministic else 3)
            return {"physical:abc": stats}
        baseline = group([1., 3., 2.])
        candidate = group([2., 2., 2.])
        group_diff = compare_groups(candidate, baseline)["abc"]
        self.assertEqual(group_diff["targets"], 22)
        self.assertEqual([r["minADE_m"] for r in group_diff["paired_seed_deltas"]], [1., -1., 0.])
        self.assertEqual(compare_groups(group([1.], True), baseline)["abc"]["paired_seed_deltas"], [])
        candidate["physical:abc"]["validation_targets_per_seed"] = 21
        with self.assertRaisesRegex(ValueError, "分母"):
            compare_groups(candidate, baseline)

    def test_failure_examples_keep_ties_and_successes_out_of_miss_list(self):
        ours = {"miss":np.array([False, True, True]), "minADE_m":np.array([1., 2., 8.])}
        gru = {"miss":np.array([False, True, False]), "minADE_m":np.array([1., 2., 3.])}
        selected = failure_ids(ours, gru)
        self.assertEqual(set(selected), {1, 2})
        self.assertEqual(len(selected[2]), 2)
        self.assertEqual(failure_ids({"miss":np.zeros(3,bool), "minADE_m":np.zeros(3)}, gru), {})

    def test_missing_seeds_rejected_before_prediction_files_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            publish(run/"manifest.json", {"config":{"comparison_arm":"constant_lr"}})
            publish(run/"status.json", {"status":"completed","requested_seeds":[17]})
            with self.assertRaisesRegex(ValueError, "三种子"):
                candidate_rows(run,{})

    def test_tampered_decoder_contract_rejected_before_reading_any_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            publish(run / "status.json", {"run_id": run.name, "status": "completed", "requested_seeds": [17, 29, 43]})
            for arm, decoder in (("constant_lr","direct"), ("incremental","incremental"),
                                 ("velocity_residual","velocity_residual")):
                config = {"comparison_arm": arm, "schedule_kind": "constant", "decoder": decoder,
                          "future_dt_s": .1, "learning_rate": .0003}
                for field, forged in (("comparison_arm","other"), ("schedule_kind","cosine"),
                                      ("decoder","other"), ("future_dt_s",.2), ("learning_rate",.003)):
                    with self.subTest(arm=arm, field=field):
                        recipe = {**config, field: forged}
                        publish(run / "manifest.json", {"run_id":run.name, "config":config,
                                "contract":{"recipe":recipe}})
                        with self.assertRaisesRegex(ValueError, "contract.recipe." + field):
                            candidate_rows(run,{})

    def test_artifact_relocation_cannot_escape_drive(self):
        root=Path.cwd().resolve()
        self.assertEqual(relocated(root,"H:/before/artifacts/节点资料/a"),(root/"artifacts/节点资料/a").resolve())
        with self.assertRaisesRegex(ValueError, "越界"):
            relocated(root,"H:/before/artifacts/../../elsewhere")
