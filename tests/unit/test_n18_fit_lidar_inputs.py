import io
import unittest
import zipfile

from occluactisafe.data.spd_lidar_inputs import _extended, directory, member


class LidarArchiveTests(unittest.TestCase):
    def test_central_directory_and_only_named_payload_with_crc(self):
        pcd = b"# .PCD v0.7\nFIELDS x y z\nPOINTS 1\nDATA ascii\n1 2 3\n"
        target = io.BytesIO()
        with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
            z.writestr("velodyne/000112.pcd",pcd)
            z.writestr("velodyne/000225.pcd",pcd*3)
        data=target.getvalue()
        class Parts:
            sizes=[len(data)]
            def read(self,disk,offset,length):
                return data[offset:offset+length]
        entries, audit = directory(Parts())
        self.assertEqual(audit["pcd_count"],2)
        self.assertEqual(member(Parts(),entries["000112.pcd"]),pcd)
        damaged = dict(entries["000112.pcd"],crc=0)
        with self.assertRaisesRegex(ValueError,"CRC32"):
            member(Parts(),damaged)

    def test_zip64_offsets_above_4gib_preserve_order(self):
        extended = b"\x01\x00\x08\x00"+(4_800_000_000).to_bytes(8,"little")
        self.assertEqual(_extended(extended,6400,5200,0xffffffff,1),[6400,5200,4_800_000_000,1])
