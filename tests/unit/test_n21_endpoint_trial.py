import unittest
from copy import deepcopy

import numpy as np

from scripts import score_n21_endpoint_trial as endpoint


class EndpointTrialTests(unittest.TestCase):
    def test_single_factor_and_budget_are_strict(self):
        recipe = dict(comparison_arm=endpoint.BASE, decoder=endpoint.BASE, schedule_kind="constant", future_dt_s=.1,
                      learning_rate=.0003, batch_size=64, num_modes=6)
        old = {"contract": {"recipe": recipe, "data": {"cache": "same"}, "budget": {"steps": 20000}}}
        new = deepcopy(old)
        new["contract"]["recipe"].update(comparison_arm=endpoint.ARM, endpoint_loss_weight=.25)
        new["config"] = deepcopy(new["contract"]["recipe"])
        endpoint.validate_recipe(new, old)
        for k, v in (("comparison_arm", endpoint.BASE), ("decoder", "direct"), ("endpoint_loss_weight", 1.),
                     ("learning_rate", .001), ("batch_size", 16), ("added_parameter", "x")):
            with self.subTest(k=k):
                altered = deepcopy(new)
                altered["contract"]["recipe"][k] = altered["config"][k] = v
                with self.assertRaises(ValueError):
                    endpoint.validate_recipe(altered, old)
        for section in ("data", "budget"):
            altered = deepcopy(new)
            altered["contract"][section] = {}
            with self.assertRaises(ValueError):
                endpoint.validate_recipe(altered, old)
        altered = deepcopy(new)
        altered["config"]["decoder"] = "direct"
        with self.assertRaises(ValueError):
            endpoint.validate_recipe(altered, old)

    def test_step_losses_use_unweighted_endpoint_and_float32_rounding(self):
        raw = {"loss": "4.0000001", "regression_loss": 1, "classification_loss": 2, "endpoint_loss": 4}
        self.assertEqual(endpoint.loss_trace([raw, raw])["positive_steps"], 2)
        for changes in (dict(loss=3.), dict(loss=7.), dict(endpoint_loss=-1), dict(endpoint_loss=float("nan"))):
            with self.assertRaises(ValueError):
                endpoint.loss_trace([{**raw, **changes}])
        with self.assertRaises((ValueError, KeyError)):
            endpoint.loss_trace([{k: v for k, v in raw.items() if k != "endpoint_loss"}])

    def test_all_three_promotion_conditions_apply_to_original_velocity(self):
        source = dict(validation_targets_per_seed=11808, independent_seeds=3, MissRate={"mean": .5},
                      minFDE_m={"mean": 3.}, minADE_m={"mean": 1.25})
        for miss, ade, fde, expected in ((.49, 1.25, 3., True), (.5, 1., 2., False),
                                         (.49, 1.2500001, 1., False), (.49, 1., 3.0001, False)):
            candidate = dict(source, MissRate={"mean": miss}, minADE_m={"mean": ade}, minFDE_m={"mean": fde})
            with self.subTest(miss=miss, ade=ade, fde=fde):
                self.assertEqual(endpoint.decision(candidate, source)["replace_velocity_residual_for_TFD_development"], expected)
        with self.assertRaisesRegex(ValueError, "分母"):
            endpoint.decision(dict(source, validation_targets_per_seed=11807), source)

    def test_miss_flips_are_disjoint_and_seed_differences_are_paired(self):
        old = {"miss": np.array([True, False, True, False, False])}
        new = {"miss": np.array([False, False, True, True, True])}
        self.assertEqual(endpoint.pair_counts(new, old, np.array([True, True, True, True, False])),
                         dict(targets=4, both_hit=1, both_missed=1, newly_missed=1, recovered=1, new_misses=2, prior_misses=2))
        part = {"validation_targets_per_seed": 7, "independent_seeds": 3,
                **{k: {"mean": 4., "raw": [1., 4., 7.]} for k in endpoint.METRICS}}
        other = {**part, "ADE_m": {"mean": 3., "raw": [2., 2., 5.]}}
        paired = endpoint.paired_scores({"group": part}, {"group": other})["group"]
        self.assertEqual(paired["target_seed_pairs"], 21)
        self.assertEqual(paired["candidate_minus_reference"]["ADE_m"], {"mean": 1., "by_seed": {"17": -1., "29": 2., "43": 2.}})
