import unittest

import numpy as np
import torch

from occluactisafe.evaluation.spd_roi_features import crop_rgb, group_for, pooled, tensor_digest


class RoiFeaturesTests(unittest.TestCase):
    def test_native_rgb_odd_letterbox_and_clipped_floor_ceil(self):
        image = np.zeros((12,19,3),dtype=np.uint8)
        image[:] = [234,13,71]
        tile, info = crop_rgb(image, [.1,1.2,18.9,8.])
        self.assertEqual(info["crop_ltrb_exclusive"], [0,0,19,9])
        self.assertEqual(info["resized_wh"], [128,61])
        self.assertEqual(info["pad_left_top"], [0,33])
        np.testing.assert_array_equal(tile[33,64], [234,13,71])
        self.assertTrue(np.all(tile[:33] == 114))
        self.assertTrue(np.all(tile[-34:] == 114))
        with self.assertRaises(ValueError):
            crop_rgb(image, [1,1,1,4])

    def test_pooling_channel_order_and_unit_norm(self):
        value = torch.zeros(1,640,8,8)
        value[0,0,:4,:4] = 4
        value[0,1,4:,4:] = 8
        result = pooled(value)
        self.assertEqual(tuple(result.shape), (1,3200))
        selected = result[0,[0,1,640,647]]
        expected = torch.tensor([1.,2.,4.,8.])
        torch.testing.assert_close(selected,expected/torch.linalg.vector_norm(expected))
        self.assertAlmostEqual(torch.linalg.vector_norm(result).item(),1.,places=6)
        with self.assertRaisesRegex(ValueError,"归一化"):
            pooled(torch.zeros_like(value))

    def test_denies_non_training_keys_and_splits_full_sequence(self):
        r=dict(key="spd_vehicle-side_0001_001234", side="vehicle-side", site="s", sequence="0001", frame="001234")
        self.assertEqual(group_for(r,{r["key"]},{"s-0001":"heldout_fit"}),"heldout_fit")
        with self.assertRaisesRegex(ValueError,"train_keys"):
            group_for(r,set(),{"s-0001":"fit_selection"})

    def test_checksum_sensitive_to_buffers_dtype_name_and_values(self):
        a=torch.tensor([[1.,2.]])
        h=tensor_digest([("a",a)])
        self.assertNotEqual(h,tensor_digest([("a",a.half())]))
        self.assertNotEqual(h,tensor_digest([("b",a)]))
        self.assertNotEqual(h,tensor_digest([("a",a+1)]))
