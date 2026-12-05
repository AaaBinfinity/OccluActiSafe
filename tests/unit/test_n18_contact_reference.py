import unittest

import numpy as np

from occluactisafe.evaluation.spd_contact_oracle import bound_projection, errors_for_box_pair


class ContactTests(unittest.TestCase):
    def test_known_ground_does_not_fix_wrong_pixel(self):
        pose = np.array([[1.,0.,0.,0.],[0.,0.,1.,0.],[0.,-1.,0.,2.],[0.,0.,0.,1.]])
        k = np.array([[500.,0.,300.],[0.,500.,200.],[0.,0.,1.]])
        world=np.array([0.,20.,0.])
        cam=np.array([0.,2.,20.])
        result=errors_for_box_pair(k,pose,world,cam,[280.,220.,320.,250.],[280.,220.,320.,255.],(640,480))
        self.assertAlmostEqual(result["ground_plane_m"]["gt_box"],0.)
        self.assertAlmostEqual(result["ground_plane_m"]["projected_footprint"],0.)
        self.assertAlmostEqual(result["ground_plane_m"]["raw_detection"],20-1000/55)
        self.assertGreater(result["perturbation_m"]["height_5cm"],0)
        with self.assertRaisesRegex(ValueError,"parallel"):
            bound_projection([300,200],k,pose,0)
        with self.assertRaisesRegex(ValueError,"behind"):
            bound_projection([300,190],k,pose,0)
