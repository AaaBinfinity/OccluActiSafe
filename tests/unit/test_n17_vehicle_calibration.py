"""车辆工作点的抽样隔离、固定操作点、六组等权和后端绑定。"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from occluactisafe.evaluation.detection_metrics import GroundTruthObject
from occluactisafe.experiments.detector_vehicle_calibration import (
    GRID, PREFIX, SEEDS, SIDES, choose_threshold, read_backend_decision, select_keys, totals_for_frame)
from occluactisafe.perception.types import Detection, ZeroAreaPrediction


class VehicleCalibrationTests(unittest.TestCase):
    def test_keys_rank_within_camera_after_role_key_and_episode_exclusions(self):
        def line(key, side, episode='fit1', domain='SPD', role='train'):
            return json.dumps(dict(key=key, domain=domain, role=role, camera_side=side,
                                   namespace={'episode_id':episode})).encode()

        split = dict(train_keys=['seen'], dev_keys=['dev'], confirmation_site='hold_site',
                     sites={'fit_site':{'fit_episodes':['fit1']}, 'hold_site':{'fit_episodes':['held']}})
        excluded = {'confirm_keys':['hold_key']}
        lines = [line('seen',SIDES[0]), line('dev',SIDES[0]), line('hold_key',SIDES[0]),
                 line('other_fit_site',SIDES[0],'held'), line('other_episode',SIDES[0],'dev_ep'),
                 line('sim',SIDES[0],domain='CARLA'), line('old_val',SIDES[0],role='model_val')]
        expected = []
        for camera, side in enumerate(SIDES):
            keys = [f'camera{camera}_{i}' for i in range(6)]
            expected.extend(sorted(keys,key=lambda k:sha256((PREFIX+k).encode()).hexdigest())[:3])
            lines.extend(line(k,side) for k in keys)
        self.assertEqual(select_keys(reversed(lines), split, excluded, 3), expected)
        with self.assertRaisesRegex(ValueError, '不足或重复'):
            select_keys(lines + lines[-1:], split, excluded, 3)

    def test_threshold_includes_equal_score_and_zero_area_fp_only_for_vehicle(self):
        box = (0,0,8,8)
        gt = [GroundTruthObject(box,'vehicle','v1'), GroundTruthObject(box,'pedestrian','p1')]
        predictions = [Detection(box,.20,'vehicle'), Detection(box,.96,'pedestrian'),
                       ZeroAreaPrediction((0,0,0,8),.15,'vehicle')]
        counts = totals_for_frame((.15,.20,.25), gt, predictions)
        self.assertEqual(counts[.15], Counter(tp=1, fp=1, fn=0))
        self.assertEqual(counts[.20], Counter(tp=1, fp=0, fn=0))
        self.assertEqual(counts[.25], Counter(tp=0, fp=0, fn=1))

    def test_macro_six_group_mean_and_lower_tie_break(self):
        totals = {}
        for seed in SEEDS:
            for side in SIDES:
                for threshold in GRID:
                    # 最大组单独喜欢 .15，另外五组喜欢 .20/.25。
                    if (seed, side) == (SEEDS[0],SIDES[0]):
                        tp = 900 if threshold == .15 else 500
                        totals[seed,side,threshold] = dict(tp=tp,fp=0,fn=1000-tp)
                    else:
                        fp = 0 if threshold in (.20,.25) else 8
                        totals[seed,side,threshold] = dict(tp=8,fp=fp,fn=0)
        threshold, curves = choose_threshold(totals)
        self.assertEqual(threshold,.20)
        self.assertEqual([r['threshold'] for r in curves],list(GRID))
        self.assertEqual(len(curves),13)
        self.assertTrue(all(len(r['groups'])==6 for r in curves))
        totals[SEEDS[0],SIDES[0],.15] = Counter(tp=0,fn=0,fp=3)
        with self.assertRaisesRegex(ValueError, '真实车辆'):
            choose_threshold(totals)

    def test_backend_decision_is_bound_to_bytes_and_requested_backend(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'决定.json'
            path.write_text('{"selected_backend": "torchvision"}', encoding='utf-8')
            self.assertEqual(read_backend_decision(path,'torchvision'),sha256(path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, '不一致'):
                read_backend_decision(path,'original')
