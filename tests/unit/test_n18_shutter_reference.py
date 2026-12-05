import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from occluactisafe.data.spd_projection import VEHICLE, ROADSIDE
from occluactisafe.evaluation.spd_shutter_reference import bottom_lidar, interpolate_camera


class ShutterReferenceTests(unittest.TestCase):
    def make_geometry(self, shutter=50_000, times=(0,100_000)):
        poses = {}
        for i,t in enumerate(times):
            pose = np.eye(4)
            pose[:3,:3] = Rotation.from_euler("z",i*90,degrees=True).as_matrix()
            pose[0,3] = i*4.
            poses[str(i)] = pose
        return SimpleNamespace(rows={(s,"a","0"):{"image_timestamp":shutter} for s in (VEHICLE,ROADSIDE)},
            pose_samples={"a":[(t,str(i)) for i,t in enumerate(times)]},
            camera=lambda s,seq,fid:(None,None,poses[fid],None))

    def test_bracket_world_pose_uses_distinct_later_sample(self):
        pose,refs,reason = interpolate_camera(self.make_geometry(),VEHICLE,"a","0")
        self.assertEqual((refs,reason),([(0,"0"),(100000,"1")],"offline_bracketed"))
        np.testing.assert_allclose(pose @ [1.,0.,0.,1.],[2+2**-.5,2**-.5,0,1])

    def test_endpoint_fixed_camera_and_no_extrapolation(self):
        for shutter,times,reason in [(0,(0,100000),"exact"),(-1,(0,100000),"shutter_outside_navigation_support"),
                (120000,(0,100000),"shutter_outside_navigation_support"),(1,(0,200001),"navigation_gap_over_200ms"),
                (1,(0,0,100000),"ambiguous_navigation_timestamp")]:
            pose,_,label = interpolate_camera(self.make_geometry(shutter,times),VEHICLE,"a","0")
            self.assertEqual(label,reason)
            self.assertEqual(pose is None,reason!="exact")
        self.assertEqual(interpolate_camera(self.make_geometry(),ROADSIDE,"a","0")[2],"fixed_published")

    def test_ground_reference_is_bottom_not_optical_center(self):
        p=bottom_lidar({"3d_location":{"x":5.,"y":2.,"z":4.},"3d_dimensions":{"h":2.}})
        np.testing.assert_array_equal(p,[5.,2.,3.,1.])

    def test_online_modules_do_not_import_offline_sensitivity(self):
        root = Path(__file__).resolve().parents[2]/"src/occluactisafe"
        for folder in ("perception","core","simulation"):
            for path in (root/folder).rglob("*.py"):
                tree = ast.parse(path.read_text("utf-8-sig"))
                for node in ast.walk(tree):
                    if isinstance(node,(ast.Import,ast.ImportFrom)):
                        self.assertNotIn("spd_shutter", ast.unparse(node), path.as_posix())
