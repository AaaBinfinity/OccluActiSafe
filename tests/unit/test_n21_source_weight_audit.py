import unittest

import numpy as np

from scripts.audit_n21_source_weights import select_cases


class SourceWeightExamples(unittest.TestCase):
    def test_selects_only_target_position_bit_in_frozen_order(self):
        bits = np.zeros((6, 2, 3, 2), dtype=np.uint8)
        bits[:, 1] = 255
        bits[1, 0, :, 0] = 1
        bits[1, 0, :, 1] = 254
        bits[2, 0, 0] = 1
        bits[3:5, 0, :, 0] = 1
        self.assertEqual(select_cases(bits), {"仅车端": {"first": 1, "count": 3},
                                             "车路双源": {"first": 2, "count": 1}})

    def test_keeps_absent_examples_absent(self):
        bits = np.zeros((3, 1, 2, 2), dtype=np.uint8)
        for result in select_cases(bits).values():
            self.assertEqual(result, {"first": None, "count": 0})
