import unittest

from occluactisafe.evaluation.spd_stereo_input import SIDES, contiguous, select_pairs


def pair(v,i,stamp):
    return {side:{"frame_id":str(fid),"timestamp_us":stamp} for side,fid in zip(SIDES,(v,i))}


class StereoInputTests(unittest.TestCase):
    def test_prefers_longest_segment_and_resets_at_both_camera_gaps(self):
        pairs = [pair(x,x+10,100_000*x) for x in (0,1,4,5,6,8,9)]
        rows = list(select_pairs(reversed(pairs),limit=4))
        self.assertEqual([(r[SIDES[0]]["frame_id"],seg) for r,seg in rows],[("0",1),("4",2),("5",2),("6",2)])
        self.assertFalse(contiguous(pair(0,1,0),pair(1,3,100_000)))
        self.assertFalse(contiguous(pair(0,1,0),pair(1,2,300_000)))

    def test_limit_each_sequence_and_empty(self):
        self.assertEqual(list(select_pairs([])),[])
        result = list(select_pairs([pair(x,x,x*100_000) for x in range(12)]))
        self.assertEqual(len(result),8)
        self.assertEqual({s for _,s in result},{1})
