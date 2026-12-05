import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from PIL import Image

from occluactisafe.evaluation.spd_dual_study import figures, track_series
from occluactisafe.evaluation.spd_source_replay import ARM_KEYS, ONLINE


class DualFiguresTests(unittest.TestCase):
    def test_sample_chosen_without_labels_and_charts_use_frozen_data(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for now in (1., 2.):
                agent = dict(unified_id="A", xy_m=[now,0.], last_seen_time=now-.1, age_s=.1,
                             covariance_xy_m2=[[1.,0.],[0.,2.]], sources=[
                                 dict(key=["s-01","vehicle","s-01","vehicle-side","tracker"],
                                      observation_time=now-.1, measurement_xy_m=[now,0.])])
                rows.append(dict(episode="s-01", cutoff_s=now,
                                 arms={arm:dict(agents=[agent]) for arm in ARM_KEYS}))
            (root/ONLINE).write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
            trace = track_series(root/ONLINE)
            self.assertEqual(trace["distinct_source_updates"], 2)
            self.assertEqual(trace["selected_source_key"][-1], "tracker")
            summary = dict(reference_frames=2, arms={arm:dict(correct_frames=1) for arm in ARM_KEYS},
                           paired=dict(both_correct=1, vehicle_only=0, joint_only=0, neither_correct=1))
            (root/"双臂物理目标覆盖汇总.json").write_text(json.dumps(summary), encoding="utf8")
            self.assertEqual(figures(root, summary), 4)
            graph = json.loads((root/"中文图集"/"双臂回放图表来源与哈希.json").read_bytes())
            self.assertEqual(len(graph["sources"]), 3)
            for entry in graph["assets"]:
                path = root/"中文图集"/entry["path"]
                if path.suffix == ".png":
                    with Image.open(path) as im:
                        im.load()
                else:
                    self.assertTrue(ElementTree.parse(path).getroot().tag.endswith("svg"))
