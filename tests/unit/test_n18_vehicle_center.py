import unittest

import numpy as np

from occluactisafe.evaluation.carla_center_study import _pairs
from occluactisafe.perception.calibration import carla_camera_to_project
from occluactisafe.perception.vehicle_center import BoxView, corners, estimate_center, projected_edges


class VehicleCenterTests(unittest.TestCase):
    def test_known_footprint_recovered_from_one_or_two_perspectives(self):
        K = np.array([[800.,0,960.],[0.,800.,540.],[0.,0.,1.]])
        ground = np.array([0.,0.,1.,0.])
        target = np.array([20.,1.5])
        sizes = [(4.4,1.8,1.55),(6.,2.2,2.1)]
        vertices = corners(target,np.array(sizes[0]),0.,ground)
        views = []
        for y in (0.,4.):
            ue = np.eye(4)
            ue[:3,3] = [0.,y,2.]
            pose = np.linalg.inv(carla_camera_to_project(ue))
            box = projected_edges(vertices, BoxView((),pose,K))
            views.append(BoxView(tuple(box),pose,K))
        templates = [dict(id=str(i),lwh_m=shape) for i,shape in enumerate(sizes)]
        for visible in (views[:1],views):
            result = estimate_center(visible,target-[1.,.2],ground,[[20.,0.,1.,0.]],templates)
            self.assertEqual(result["selected"]["template"],"0")
            self.assertEqual(result["reference_point"],"estimated_footprint_center")
            np.testing.assert_allclose(result["xy_m"],target,rtol=0,atol=1e-5)
            self.assertEqual(len(result["candidates"]),6)
            self.assertGreaterEqual(np.linalg.eigvalsh(result["covariance_m2"]).min(),.25)

    def test_behind_camera_and_degenerate_lane_support(self):
        view = BoxView((0,0,10,10),np.eye(4),np.eye(3))
        self.assertIsNone(projected_edges(np.array([[1,1,-1.]]),view))
        with self.assertRaisesRegex(ValueError,"切向"):
            estimate_center([view],[0.,0.],[0.,0.,1.,0.],[[0.,0.,0.,0.]],[])

    def test_cross_camera_gate_respects_class_and_maximum_distance(self):
        def track(cls,x):
            return dict(category=cls,xy_m=(x,0.))
        a = [track("vehicle",0.),track("vulnerable_road_user",1.)]
        b = [track("vulnerable_road_user",0.),track("vehicle",5.01)]
        self.assertEqual(_pairs(a,b),[(1,0,1.)])
        self.assertEqual(_pairs(a,[]),[])
