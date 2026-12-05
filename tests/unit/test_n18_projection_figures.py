import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from PIL import Image

from occluactisafe.data.adapters.spd import sha256_file
from occluactisafe.evaluation.projection_figures import _metric_rows, write_study_figures


def write_lines(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


class ProjectionFigureTests(unittest.TestCase):
    def test_render_raw_sources_keep_denominators_missing_positions_and_sha(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, dev = root/"run", root/"development"
            spd_dir, carla_dir = run/"spd", run/"carla"
            image = root/"rgb.png"
            Image.new("RGB", (96, 64), (70, 75, 85)).save(image)
            meta = dict(original_source_image=str(image), image_sha256=sha256_file(image),
                        width=96, height=64, gt=[dict(xyxy=[5, 10, 12, 20])],
                        namespace=dict(episode_id="mechanism"), timestamp_s=1.)
            spd = dict(meta, key="spd_fixture", domain="SPD", camera_side="vehicle-side")
            carla = dict(meta, key="carla_fixture", domain="CARLA", camera_side="roadside")
            index = dev/"验证数据元信息/逐帧数据索引.jsonl"
            write_lines(index, [spd, carla])
            s_path = spd_dir/"逐帧逐目标离线定位评分.jsonl"
            c_path = carla_dir/"逐目标可见接地点代理.jsonl"
            write_lines(s_path, [dict(key=spd["key"], references=[
                dict(distance_band="0_20", track_id=None, error_m=None, ground_truth_xy_m=[8.,0.],
                     gt_track_id="s1")])])
            write_lines(spd_dir/"真实像素轨迹与投影审计.jsonl", [dict(key=spd["key"], tracks=[
                dict(xyxy=[7, 15, 25, 30], valid=False)])])
            write_lines(c_path, [dict(key=carla["key"], role="roadside", range_bin="20_40m", raw_index=0,
                proxy_error_m=.25, reference_xy_proxy_m=[35.,2.], predicted_xy_m=[35.25,2.], track_id="c1")])
            write_lines(carla_dir/"逐预测投影及无效原因.jsonl",
                        [dict(key=carla["key"], xyxy=[2,6,10,12], valid=True)])
            data = _metric_rows(s_path, c_path, {spd["key"]:spd, carla["key"]:carla})
            self.assertEqual([(r["domain"],r["error"],r["matched"]) for r in data],
                             [("SPD", None, False), ("CARLA", .25, True)])
            figures = write_study_figures(run, root, dev)
            self.assertEqual(figures["figure_files"], 10)
            self.assertEqual(figures["sources_sha256"][str(image)], sha256_file(image))
            for figure in figures["outputs"]:
                target = run/"中文图集"/figure["file"]
                self.assertEqual(sha256_file(target), figure["sha256"])
                self.assertTrue(set(figure["sources"]).issubset(figures["sources_sha256"]))
                if target.suffix == ".svg":
                    self.assertTrue(ET.parse(target).getroot().tag.endswith("svg"))
                else:
                    with Image.open(target) as opened:
                        self.assertGreater(opened.width, 100)
                        opened.verify()


if __name__ == "__main__":
    unittest.main()
