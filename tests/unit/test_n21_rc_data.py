import unittest

import numpy as np
import polars as pl

from occluactisafe.prediction.rc_data import build_road_features, mutual_history
from occluactisafe.prediction.rc_lane_relations import RoadRelations,proper_cross


class RCSourceTests(unittest.TestCase):
    def test_confirmation_needs_two_past_ticks_and_ambiguous_restarts(self):
        car=np.zeros((1,5,2))
        road=np.zeros((2,5,2))
        road[0,:,0]=.2
        road[1,:,0]=8
        road[1,2,0]=.4
        accepted,count=mutual_history(car,np.ones((1,5),bool),road,np.ones((2,5),bool))
        self.assertEqual(accepted.tolist(),[[-1,0,-1,-1,0]])
        self.assertEqual(count["accepted"],2)
        self.assertEqual(count["ambiguous_or_not_mutual"],1)
        road[:,4]=5555
        changed,_=mutual_history(car,np.ones((1,5),bool),road,np.ones((2,5),bool))
        np.testing.assert_array_equal(accepted[:,:4],changed[:,:4])

    def test_counters_include_unmatched_single_source_and_missing_grid(self):
        a=np.zeros((2,3,2));b=np.zeros((0,3,2))
        matched,counts=mutual_history(a,np.ones((2,3),bool),b,np.zeros((0,3),bool))
        self.assertTrue((matched==-1).all())
        self.assertEqual(counts["vehicle_observations"],6)
        self.assertEqual(counts["accepted"],0)

    def test_road_velocity_uses_real_past_interval_and_never_future(self):
        def frame(last):
            return pl.DataFrame({"id":["200","200","200","200"],"timestamp":[100.,100.2,100.3,105.],
                "x":[1000.,1002.,1003.,last],"y":[2000.]*4,"v_x":[None]*4,"v_y":[None]*4,"theta":[0.]*4})
        args=(100.,np.array([1000.,2000.,0.]),np.array([0.,0.]))
        ids,a,m,seen,dt=build_road_features(frame(1005.),*args)
        _,b,other_mask,_,_=build_road_features(frame(9999.),*args)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(m,other_mask)
        self.assertEqual(ids.tolist(),["200"])
        self.assertFalse(seen[0,1])
        self.assertFalse(m[0,0,2])
        self.assertAlmostEqual(dt[0,2],.2)
        self.assertAlmostEqual(a[0,2,2],10)
        self.assertTrue(m[0,3,4])

    def test_boundary_unique_same_lane_and_verified_crossing(self):
        x=np.array([[-3,0],[3,0]])
        y=np.array([[0,-3],[0,3]])
        roads=RoadRelations([("x",x,x+[0,.5],x-[0,.5],True),
                             ("y",y,y+[.5,0],y-[.5,0],True)])
        ids,edges,known=roads.relations(np.array([[-2.,0.],[0.,2.],[0.,0.],[99.,0.]]),5)
        self.assertEqual(ids.tolist(),[0,1,-1,-1,-1])
        self.assertTrue(edges[0,1] and known[1,0])
        self.assertFalse(known[2].any())
        self.assertFalse(proper_cross(x,np.array([[3,0],[5,2]])))
