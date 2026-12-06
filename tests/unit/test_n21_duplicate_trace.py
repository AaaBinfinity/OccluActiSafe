"""TFD 同 ID 同格多行的离线案例图必须遵循 N04 读入次序。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
from audit_n21_pair_failures import raw_history
from audit_n21_duplicate_ids import duplicate_groups


class DuplicateTest(unittest.TestCase):
    def test_keep_earliest_valid_row_and_alternatives(self):
        rows=[dict(id="1",tag=tag,x=x,y="0",timestamp="1.1") for tag,x in
              (("OTHERS","nan"),("OTHERS","2"),("TARGET_AGENT","21"))]
        rows.append(dict(rows[-1],timestamp="1.3"))
        records=raw_history(rows,"1",1.,1)
        self.assertEqual(list(records),[1])
        self.assertEqual([(r["csv_line"],r["tag"],r["xy_m"][0]) for r in records[1]],
                         [(3,"OTHERS",2.),(4,"TARGET_AGENT",21.)])

    def test_count_target_future_and_only_history_neighbors(self):
        rows=["timestamp,id,tag,x,y"]
        for t in (1.2,6.):
            for track in ("1","2","unused"):
                rows.extend([f"{t},{track},OTHERS,1,1",f"{t},{track},TARGET_AGENT,4,5"])
        cases=duplicate_groups("\n".join(rows).encode(),["1","2"],1.)
        self.assertEqual({r["scope"] for r in cases},{"neighbor_history","target_history","target_future"})
        self.assertEqual(len(cases),3)
        self.assertTrue(all(g["max_pair_distance_m"]==5 and g["earliest_other_with_target_alternative"] for g in cases))
