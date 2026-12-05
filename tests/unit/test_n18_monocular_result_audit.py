import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from occluactisafe.evaluation.audit_monocular_calibration import ARMS, RAW, TABLE, audit, digest


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def reference(index, error):
    return {
        "gt_track_id": str(index), "camera_token": f"token{index}", "fine_class": "Car",
        "gt_xyxy": [10, 10, 20, 20], "ground_truth_xy_m": [3., 4.],
        "distance_band": "0_20", "sensor_distance_m": 5., "occlusion": "0", "truncation": "0",
        "track_id": str(index) if error is not None else None, "valid_projection": error is not None,
        "projected_xy_m": [3. + error, 4.] if error is not None else None, "error_m": error,
    }


def build_fixture(root):
    table = {}
    for (fold, name), seq in zip(RAW.items(), ("0001", "0002"), strict=True):
        table[fold] = {}
        rows = []
        for arm in ARMS:
            refs = [reference(i, error) for i, error in enumerate([1., 3., None])]
            rows.append(dict(key=f"spd_vehicle-side_{seq}_000001", side="vehicle-side",
                             arm=arm, references=refs, extras=[], out_of_scope={}))
            empty_band = dict(reference_count=0, matched_count=0, valid_count=0, p50_m=None, p95_m=None)
            near = dict(reference_count=3, matched_count=2, valid_count=2, p50_m=2., p95_m=2.9)
            table[fold][arm] = {"by_distance": {"0_20": near, "20_40": empty_band, "40_plus": empty_band}}
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    write_json(root / TABLE, table)
    fig_dir = root / "中文图集"
    fig_dir.mkdir()
    png, svg = fig_dir / "误差.png", fig_dir / "误差.svg"
    Image.new("RGB", (10, 10)).save(png)
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    write_json(fig_dir / "单目图表来源与哈希.json", {
        "sources": {name: digest(root / name) for name in RAW.values()},
        "assets": [{"path": p.name, "sha256": digest(p)} for p in (png, svg)],
    })


class MonocularResultAuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        build_fixture(self.root)

    def test_recompute_errors_percentiles_and_all_ground_truth(self):
        result = audit(self.root)
        self.assertEqual(result["figures"]["figure_pairs"], 1)
        near = result["folds"]["fit"]["by_arm"]["monocular"]["0_20"]
        self.assertAlmostEqual(near["p95_m"], 2.9)
        self.assertEqual((near["reference_count"], near["valid_count"]), (3, 2))

    def test_detect_wrong_denominator(self):
        path = self.root / TABLE
        table = json.loads(path.read_text("utf-8"))
        table["heldout"]["baseline"]["by_distance"]["0_20"]["reference_count"] = 2
        write_json(path, table)
        with self.assertRaisesRegex(ValueError, "reference_count"):
            audit(self.root)

    def test_detect_reused_sequence_and_wrong_ground_point(self):
        path = self.root / RAW["heldout"]
        rows = path.read_text("utf-8")
        path.write_text(rows.replace("_0002_", "_0001_"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "共享物理序列"):
            audit(self.root)
        path.write_text(rows.replace("[4.0, 4.0]", "[5.0, 4.0]"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "欧氏误差"):
            audit(self.root)

    def test_detect_corrupted_image_even_if_raw_inputs_ok(self):
        path = self.root / "中文图集" / "误差.png"
        path.write_bytes(path.read_bytes() + b"edit")
        with self.assertRaisesRegex(ValueError, "SHA"):
            audit(self.root)
