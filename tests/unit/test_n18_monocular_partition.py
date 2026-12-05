import unittest

from occluactisafe.evaluation.spd_monocular_study import split_groups


class MonocularPartitionTests(unittest.TestCase):
    def test_hold_out_one_complete_episode_per_site(self):
        cfg = {"sites":{"A":{"fit_episodes":["A-0009","A-0005"],"dev_episodes":["A-0010"]},
                        "B":{"fit_episodes":["B-0015","B-0017"],"dev_episodes":["B-0019"]}}}
        self.assertEqual(split_groups(cfg),{"0005":("A","fit_selection"),"0009":("A","heldout_fit"),
                                           "0015":("B","fit_selection"),"0017":("B","heldout_fit")})

    def test_reject_overlapping_identities(self):
        cfg = {"sites":{"A":{"fit_episodes":["A-1","A-2"],"dev_episodes":["A-1"]}}}
        with self.assertRaisesRegex(ValueError,"leakage"):
            split_groups(cfg)
