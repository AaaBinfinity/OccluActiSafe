import unittest

import numpy as np

from occluactisafe.perception.spd_stereo import StereoView, local_ground_plane, pair_views, triangulate


class StereoTests(unittest.TestCase):
    def setUp(self):
        k = np.diag([100.,100.,1.])
        left, right = np.eye(4),np.eye(4)
        right[0,3] = 2.
        self.a = StereoView(k,left,1.)
        self.b = StereoView(k,right,1.01)
        self.target = np.array([1.,2.,10.])
        self.uv = [v.reproject(self.target) for v in (self.a,self.b)]

    def tracks(self):
        rows=[]
        for i,uv in enumerate(self.uv):
            rows.append(dict(category="vehicle",valid=True,xy_m=[1.,2.],hist=np.array([1.,0.]),
                             track_id=str(i),xyxy=[*(uv-2.),*(uv+2.)]))
        return rows

    def test_triangulation_and_legal_pair(self):
        xyz,gap,angle = triangulate(self.a,self.b,*self.uv)
        np.testing.assert_allclose(xyz,self.target,atol=1e-10)
        self.assertAlmostEqual(gap,0.)
        self.assertGreater(angle,5.)
        p,q=self.tracks()
        result,_=pair_views(self.a,self.b,[p],[q])
        self.assertEqual(result[0]["track_ids"],["0","1"])
        np.testing.assert_allclose(result[0]["xyz_m"],self.target)

    def test_no_parallel_unavailable_ambiguous_or_future_source(self):
        self.assertIsNone(triangulate(self.a,self.b,[0,0],[0,0]))
        p,q=self.tracks()
        self.assertFalse(pair_views(self.a,self.b,[p],[q,q.copy()])[0])
        later=StereoView(self.b.intrinsics,self.b.camera_to_world,1.2)
        self.assertFalse(pair_views(self.a,later,[p],[q])[0])
        self.assertFalse(pair_views(self.a,self.b,[dict(p,valid=False)],[q])[0])

    def test_local_plane_matches_current_vehicle_height(self):
        lidar=np.eye(4)
        lidar[:3,3]=[10.,5.,22.]
        np.testing.assert_allclose(local_ground_plane(lidar,2.),[0.,0.,1.,-20.])
        with self.assertRaises(ValueError):
            local_ground_plane(lidar,-1.)
