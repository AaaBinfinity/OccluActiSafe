import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
from audit_n21_sources import score_identities


class SourceIdentityAuditTests(unittest.TestCase):
    def test_all_accepted_exhaustive_without_inferring_missing_identity(self):
        # 正确、错配、缺对照、同一车存在两种官方ID，另外保留官方有配对但未接受。
        result=score_identities(["c"],["r","s"],np.array([[1,2,1,1,0]]),[
            (0,"c","r"),(1,"c","r"),(2,"c","-1"),(3,"c","r"),(3,"c","s"),(4,"c","s")])
        for key in ("accepted_agrees","accepted_disagrees","accepted_without_reference",
                    "accepted_with_ambiguous_reference","reference_pair_not_accepted"):
            self.assertEqual(result[key],1)
        self.assertEqual(result["unambiguous_published_target_times"],3)

    def test_shared_published_road_identity_does_not_prove_a_pair(self):
        result=score_identities(["a","b"],["z"],np.ones((2,1),int),[(0,"a","z"),(0,"b","z")])
        self.assertEqual(result["accepted_with_ambiguous_reference"],2)
        self.assertEqual(result["accepted_agrees"],0)
