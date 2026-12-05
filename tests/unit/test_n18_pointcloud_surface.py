import struct
import unittest

import numpy as np
from scipy.spatial import cKDTree

from occluactisafe.data.pointcloud_surface import MeasuredSurface, read_pcd, scan_ground


class PointCloudSurfaceTests(unittest.TestCase):
    def test_pcd_preserves_point_number_field_order_and_time(self):
        header = b"FIELDS z x y timestamp\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\n"
        rows = [(3.,1.,2.,17),(6.,4.,5.,23)]
        record_bytes = b"".join(struct.pack("<fffI",*r) for r in rows)
        columns = b"".join(struct.pack("<2"+fmt,*(r[i] for r in rows)) for i,fmt in enumerate("fffI"))
        compressed = bytes([len(columns)-1])+columns
        encodings=[(b"binary",record_bytes),(b"ascii",b"3 1 2 17\n6 4 5 23\n"),
                   (b"binary_compressed",struct.pack("<II",len(compressed),len(columns))+compressed)]
        for kind,payload in encodings:
            with self.subTest(kind=kind):
                xyz,time,_=read_pcd(header+b"DATA "+kind+b"\n"+payload)
                np.testing.assert_equal(xyz,[[1.,2.,3.],[4.,5.,6.]])
                np.testing.assert_equal(time["timestamp"].ravel(),[17,23])

    def test_dynamic_actor_and_source_indices(self):
        xyz=np.array([[.1,0.,3.],[.2,0.,3.],[1.,.8,0.],[1.1,.7,.03],[1.,.9,.01],[1.1,.8,0.]])
        lab={"3d_location":{"x":.2,"y":0.,"z":3.},"3d_dimensions":{"l":.6,"w":.6,"h":1.},"rotation":0.}
        cloud,ids,counts=scan_ground(xyz,[lab],np.eye(4),cKDTree([[1.,0.]]))
        self.assertEqual(counts["inside_label_volume"],2)
        self.assertEqual(set(ids),{2,3,4,5})
        self.assertIn((0,0),cloud)

    def test_no_extrapolation_across_missing_road_and_reject_steep_slope(self):
        rows={(x,y):(.1*x,.01,10) for x,y in ((0,0),(1,0),(0,1),(1,1),(8,8))}
        surf=MeasuredSurface({"first":rows,"second":rows.copy()})
        xyz,idx=surf.intersect(np.array([2.,2.,5.]),np.array([0.,0.,-1.]))
        self.assertAlmostEqual(xyz[2],.05)
        self.assertIsNotNone(surf.valid_simplex(xyz[:2]))
        self.assertIsNone(surf.intersect(np.array([9.,9.,5.]),np.array([0.,0.,-1.])))
        self.assertIsNone(surf.valid_simplex([-10.,-10.]))
        self.assertIsNone(MeasuredSurface({"single":rows}).valid_simplex([2.,2.]))
        steep={(x,y):(2.*x,0.,4) for x,y in ((0,0),(0,1),(1,0))}
        self.assertIsNone(MeasuredSurface({"a":steep,"b":steep}).valid_simplex([1.3,1.3]))
