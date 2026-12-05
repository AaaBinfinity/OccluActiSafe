import unittest

import numpy as np

from occluactisafe.perception.appearance_retrieval import AppearanceBank, spatial_features, weighted_median


class AppearanceRetrievalTests(unittest.TestCase):
    def bank(self, sequences, tracks):
        n=len(tracks)
        rows=[dict(array_index=i,side="road",site="S",group="fit_selection",category="vehicle",
                   seq=sequences[i],track_id=str(tracks[i])) for i in range(n)]
        x=np.zeros((n,16));x[:,10]=-1
        embed=np.eye(n,dtype=np.float16)
        y=np.arange(n*3).reshape(n,3)
        return AppearanceBank("road",rows,x,embed,y),x,embed

    def test_leave_out_entire_sequence_and_deduplicate_reference_tracks(self):
        bank,x,v=self.bank(["self","other","other","other","other","other"],[0,1,1,2,3,4])
        values,refs,why=bank.retrieve("self","S","vehicle",x[0],v[0])
        self.assertIsNone(why)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(len(refs),4)
        self.assertTrue(all(r["seq"]=="other" for r in refs))
        self.assertNotIn(0,[r["array_index"] for r in refs])
        self.assertEqual(bank.retrieve("other","S","vehicle",x[0],v[0])[2],
                         "fewer_than_three_independent_reference_tracks")

    def test_geometry_scales_and_weighted_median(self):
        bank,x,v=self.bank(["one"],[1])
        self.assertEqual(bank.retrieve("one","S","vehicle",x[0],v[0])[2],"no_other_physical_sequence")
        self.assertEqual(bank.retrieve("other","S","vulnerable_road_user",x[0],v[0])[2],
                         "no_matching_site_side_coarse_class")
        np.testing.assert_allclose(spatial_features(x),np.zeros((1,4)))
        self.assertEqual(weighted_median(np.array([9,2,1]),np.array([8.,1.,1.])),9)
