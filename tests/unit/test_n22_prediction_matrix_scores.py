import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from occluactisafe.evaluation.prediction_matrix_scores import cv_archive, dispersion, score_arrays


class MatrixScoringTest(unittest.TestCase):
    def test_deterministic_target_and_unscored_native_ids(self):
        keys = [dict(source_file="a", group_id="g", track_id="1", category=0)]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "cv.csv"
            with file.open("w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                writer.writerow("source_file track_id mode relative_time_s local_x_m local_y_m prediction_valid".split())
                for t in range(1, 51):
                    writer.writerow(["a", "1", 0, t / 10, 1, 0, True])
                writer.writerow(["a", "x", 0, 1, 0, 0, True])
            pred, logits = cv_archive(file, keys, {("a", "x")})
            row = dict(keys[0], category="VEHICLE", status="scored", valid_steps="50", miss="False",
                       ADE_m=1., FDE_m=1., minADE_m=1., minFDE_m=1.)
            scores = score_arrays(keys, np.zeros((1, 50, 2)), pred, logits, [row], cv=True)
            result = dispersion([{"arm": "cv", "seed": None, "metrics": scores}])
            self.assertEqual(result["0"]["minADE_m"], {"mean": 1., "sample_sd": None, "raw": [1.]})
            with file.open("a", encoding="utf-8") as out:
                out.write("a,1,0,0.1,1,0,True\n")
            with self.assertRaisesRegex(ValueError, "唯一"):
                cv_archive(file, keys, {("a", "x")})

    def test_three_seed_sample_sd_and_missing_seed_rejected(self):
        rows = []
        for seed, error in ((17, 1.), (29, 2.), (43, 3.)):
            part = dict(targets=1, scored=1, MissRate_denominator=1, ADE_m=error,
                        FDE_m=error, minADE_m=error, minFDE_m=error, MissRate=0.)
            rows.append(dict(arm="gru", seed=seed, metrics=dict(overall=part, categories={"0": part}, strata={})))
        self.assertEqual(dispersion(rows)["overall"]["ADE_m"]["sample_sd"], 1.)
        with self.assertRaisesRegex(ValueError, "种子"):
            dispersion(rows[:2])

    def test_mode_miss_and_target_identity_must_match(self):
        keys = [dict(source_file="s", group_id="group", track_id="2", category=1)]
        row = dict(keys[0], valid_steps=50, status="scored", miss="True",
                   ADE_m=0, FDE_m=0, minADE_m=0, minFDE_m=0)
        args = (keys, np.zeros((1, 50, 2)), np.zeros((1, 6, 50, 2)), np.zeros((1, 6)))
        with self.assertRaisesRegex(ValueError, "MissRate"):
            score_arrays(*args, [row])
        with self.assertRaisesRegex(ValueError, "身份"):
            score_arrays(*args, [dict(row, group_id="other")])
