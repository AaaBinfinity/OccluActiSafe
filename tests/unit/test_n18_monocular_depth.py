import unittest

import numpy as np

from occluactisafe.perception.monocular_depth import (
    FEATURES, decode_center, encode_target, fit_forest, measure, tree_progress,
)


class MonocularDepthTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[1200.,1.5,600.],[0.,1080.,400.],[0.,0.,1.]])
        self.pose = np.array([[.1,0.,1.,12.],[1.,0.,0.,9.],[0.,-1.,.02,3.],[0.,0.,0.,1.]])
        self.xyxy = [620.,412.,731.,510.]

    def measurement(self, category="vehicle"):
        return measure(self.xyxy, (1280,720),category,"yizhuang09",self.k,self.pose)

    def test_camera_target_roundtrip_under_published_affine(self):
        box = self.measurement()
        point = np.array([1.38,1.91,21.48])
        result = decode_center(box,self.k,self.pose,encode_target(box,self.k,point))
        np.testing.assert_allclose(result["xy_m"],(self.pose @ [*point,1.])[:2],atol=1e-10)
        self.assertAlmostEqual(result["optical_depth_m"],point[2])
        self.assertEqual(box.features.shape,(len(FEATURES),))
        self.assertEqual(self.measurement("vulnerable_road_user").features[0],0.)

    def test_undefined_and_truncation_are_rejected_before_inference(self):
        for box,category,pose in (([0.,21.,43.,110.],"vehicle",self.pose),
                                  (self.xyxy,"pedestrian",self.pose),(self.xyxy,"vehicle",None)):
            with self.subTest(box=box,category=category), self.assertRaises(ValueError):
                measure(box,(1280,720),category,"yizhuang09",self.k,pose)
        with self.assertRaisesRegex(ValueError,"undefined_forward_depth"):
            encode_target(self.measurement(),self.k,[13.,5.,-1.])

    def test_tree_ledger_matches_fitted_ensemble(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(100, len(FEATURES))).astype(np.float32)
        y = x[:,:3]**2
        model = fit_forest(x,y)
        idx,ledger = tree_progress(model,x,y)
        self.assertEqual(len(ledger),96)
        np.testing.assert_allclose(ledger[-1]["rmse"],
                                   np.mean((model.predict(x[idx])-y[idx])**2,axis=0)**.5)
