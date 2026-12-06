"""验证 SPD 的选窗隔离、因果图行序、米制输出和空分母。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import evaluate_n22_spd_rc as rc


class SPDRCEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def test_future_replacements_share_valid_side_namespace_without_touching_history(self):
        row={"source_track_id":"car:9","capture_us":123400,"key":"spd_vehicle-side_0004_000891"}
        a,b=(rc.future_points(row,0,s) for s in (11.,-359.))
        self.assertEqual(len(a),50)
        self.assertEqual(a[0][1].frame,"spd_vehicle-side_0004_000892")
        self.assertEqual(a[-1][1].capture_us-row["capture_us"],5_000_000)
        self.assertTrue(all(i==row["source_track_id"] and t.capture_us==t.ready_us and t.capture_us>row["capture_us"]
                            for i,t in a+b))
        self.assertTrue(all(x[1].xy!=y[1].xy for x,y in zip(a,b)))
        one={"features":np.array([1.,2.],dtype="f4")}
        self.assertEqual(rc.check_graphs(one,[one,one]),rc.input_digest(one))
        with self.assertRaisesRegex(ValueError,"未来"):
            rc.check_graphs(one,[one,{"features":np.array([1.,3.],dtype="f4")}])

    def test_site_ordered_chunks_are_restored_exactly_once_in_original_canonical_row_order(self):
        chunks=[]
        for i,idx in enumerate(([3,1],[2,0])):
            p=self.root/f"data_{i}.npz"
            np.savez(p,values=np.array(idx,dtype="i8")[:,None],mask=np.asarray([bool(x%2) for x in idx]))
            chunks.append({"file":p.name,"indices":idx,"sha256":rc.file_sha(p)})
        values=rc.ordered_graphs(self.root,chunks,4)
        np.testing.assert_array_equal(values["values"][:,0],[0,1,2,3])
        np.testing.assert_array_equal(values["mask"],[False,True,False,True])
        chunks[-1]["indices"]=[1,0]
        with self.assertRaisesRegex(ValueError,"重复或遗漏"):
            rc.ordered_graphs(self.root,chunks,4)

    def test_meter_relative_output_restores_target_anchor_and_ego_orientation_in_float64(self):
        raw=np.zeros((1,6,50,2),dtype=np.float32)
        raw[...,0]=3.
        pose=[2_500_000.,3_000_000.,np.pi/2]
        out=rc.world_predictions(raw,np.asarray([[10.,-1.]],dtype=np.float64),[{"pose":pose}])
        self.assertEqual(out.shape,raw.shape)
        self.assertEqual(out.dtype,np.float64)
        np.testing.assert_array_equal(out[0,0,-1],[2_500_001.,3_000_013.])

    def test_incomplete_or_wrong_control_cannot_publish_seal_or_read_future(self):
        with self.assertRaisesRegex(ValueError,"缺三个种子"):
            rc.seal_predictions(self.root,{})
        rc.publish(self.root/rc.INPUT_SEAL,{"status":"sealed"})
        values={}
        for seed,sha in rc.WEIGHTS.items():
            p=self.root/f"{seed}.bin"
            p.write_bytes(bytes([seed]))
            values[str(seed)]={"path":p.name,"prediction_sha256":rc.file_sha(p),"inputs":1380,"weight_sha256":sha,
                               "future_replacement":{s:{"controlled_cuda_forwards":2,"identical":True} for s in rc.GROUPS}}
        values["43"]["future_replacement"][rc.VAL+"/reference"]["identical"]=False
        with self.assertRaisesRegex(ValueError,"负控"):
            rc.seal_predictions(self.root,values)
        self.assertFalse((self.root/rc.PRED_SEAL).exists())
        values["43"]["future_replacement"][rc.VAL+"/reference"]["identical"]=True
        signature=rc.seal_predictions(self.root,values)
        (self.root/"17.bin").write_bytes(b"changed")
        with patch.object(rc,"records",side_effect=AssertionError("不应打开离线未来")) as reader, self.assertRaises(ValueError):
            rc.open_scores(self.root,self.root,signature,{},[])
        reader.assert_not_called()

    def test_same_targets_sample_sd_no_extra_zero_denominator_oracle(self):
        def metrics(n):
            return {str(seed):{"development/reference_common":{"targets":n,"ADE_m":v,"minADE_m":v,
                                "FDE_m":v,"minFDE_m":v,"miss":v/10}} for seed,v in zip(rc.WEIGHTS,(1.,2.,3.))}
        a,b=metrics(2),metrics(2)
        combined=rc.compare_metrics(a,b)
        self.assertEqual(set(combined),{"development/reference_common"})
        s=combined["development/reference_common"]
        self.assertEqual(s["target_seed_pairs"],6)
        self.assertEqual(s["RC-STGT"]["minADE_m"],{"mean":2.,"sample_sd":1.,"values":[1.,2.,3.]})
        b["29"]["development/reference_common"]["targets"]=1
        with self.assertRaisesRegex(ValueError,"分母"):
            rc.compare_metrics(a,b)

    def test_explicit_run_must_stay_in_node_and_existing_work_is_never_overwritten(self):
        slug="n22_spd_rc_"+"a"*32
        folder=rc.run_path(self.root,slug)
        self.assertEqual(folder.parent,(self.root/rc.NODE/"02_运行产物").resolve())
        with self.assertRaisesRegex(ValueError,"运行目录"):
            rc.run_path(self.root,"../"+slug)
        folder.mkdir(parents=True)
        with patch.object(rc,"preflight",return_value=({},[],[],{})), self.assertRaises(FileExistsError):
            rc.run(self.root,"evaluate",slug)


if __name__=="__main__":
    unittest.main()
