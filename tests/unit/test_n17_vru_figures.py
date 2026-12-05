"""真实生成和重复验证四权重细类与大类研发图表的独立夹具。"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from occluactisafe.experiments.detector_vru import PRIMARY, PROTOCOL, VRU, report_counts
from occluactisafe.experiments.detector_vru_figures import FOLDER, NAMES, write_figures


class FigureTests(unittest.TestCase):
    def test_native_sources_repeatable_and_no_replacement_on_change(self):
        counts=Counter()
        for cls in PRIMARY:
            for field in ("source_gt","original_fine_tp","original_fine_pred","broad_tp","matched_same_fine"):
                counts[cls,field]=1
        for cls,n in (("vehicle",1),(VRU,2)):
            for key in ("gt","pred","tp"):
                counts[cls,key]=n
        domain=report_counts(counts)
        prototype=dict(model="YOLOv8x", algorithm_sha256="code", config_sha256="config",data_index_sha256="data",
                       protocol=PROTOCOL,negative_frames=60,negative_fp_broad=0,negative_fp_extras=0,negative_fp_all=0,
                       negative_original_by_fine={},scores={"SPD":domain,"CARLA":domain},frames={"SPD":3,"CARLA":300},
                       timing={d:{"same_run_frames":n,"same_run_e2e_p95_ms":20} for d,n in (("SPD",3),("CARLA",300))})
        labels=["official","seed_17","seed_29","seed_43"]
        arms={arm:dict(prototype,seed=None if arm=="official" else int(arm[5:]),
                       stage="pretrained" if arm=="official" else "finetuned",weight_sha256=arm,
                       predictions_sha256=arm+"prediction") for arm in labels}
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            first=write_figures(root,"confirm",arms)
            self.assertEqual(len(first),5)
            png=root/FOLDER/NAMES[2]
            self.assertEqual(png.read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
            self.assertEqual(first,write_figures(root,"confirm",arms))
            arms["seed_29"]["weight_sha256"]="other"
            with self.assertRaises(ValueError):write_figures(root,"confirm",arms)
            self.assertTrue(png.is_file())
