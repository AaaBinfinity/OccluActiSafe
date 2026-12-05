"""逐帧评分、空帧误报、跟踪输入和首次中断封存的无 GPU 机制验证。"""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from occluactisafe.experiments import detector_evaluation as evaluation
from occluactisafe.experiments import detector_research_evaluation as research
from occluactisafe.perception.adapters.ultralytics import UltralyticsDetector
from occluactisafe.perception.types import Detection, TrackNamespace, ZeroAreaPrediction


def native_result(predictions):
    boxes = MagicMock()
    boxes.__len__.return_value = len(predictions)
    for field, values in zip(('xyxy', 'conf', 'cls'), zip(*predictions)):
        getattr(boxes, field).detach.return_value.cpu.return_value.tolist.return_value = list(values)
    return [SimpleNamespace(orig_shape=(10, 10), boxes=boxes)]


class GeometryTests(unittest.TestCase):
    def detect(self, predictions, scoring=True):
        model = MagicMock()
        model.predict.return_value = native_result(predictions)
        adapter = UltralyticsDetector(model, class_map={0:'pedestrian'})
        method = adapter.detect_for_scoring if scoring else adapter.detect
        result = method(np.zeros((10,10,3), dtype=np.uint8), frame_id='1', timestamp_s=0.,
                        namespace=TrackNamespace('SPD', 'road', 'fixture'))
        model.predict.assert_called_once()
        return result

    def test_zero_only_is_scored_and_has_no_tracking_input(self):
        predictions = [((1,0,1,8),.8,0), ((1,2,8,2),.75,0), ((10,10,10,10),.6,0)]
        det, scored = self.detect(predictions)
        self.assertEqual((det.items, det.status), ((), 'empty'))
        self.assertTrue(all(isinstance(p, ZeroAreaPrediction) for p in scored))
        self.assertEqual([(p.xyxy,p.score,p.class_id) for p in scored],
                         [(xy,score,'pedestrian') for xy,score,_ in predictions])
        with self.assertRaisesRegex(ValueError,'面积必须为正'):
            self.detect(predictions, scoring=False)
        with self.assertRaisesRegex(ValueError,'面积必须为正'):
            Detection(predictions[0][0], .8, 'pedestrian')

    def test_invalid_outputs_still_fail(self):
        for coords,score in [((1,5,1,3),.8), ((3,1,1,1),.8), ((2,3,1,2),.8),
                             ((0,0,0,float('nan')),.7), ((0,0,float('inf'),0),.7),
                             ((-1,0,-1,5),.9), ((2,5,11,5),.9),
                             ((0,1,0,2),float('nan')), ((0,1,0,2),1.2)]:
            with self.subTest(coords=coords, score=score), self.assertRaises(ValueError):
                self.detect([(coords,score,0)])
        det, scored = self.detect([((0,0,0,0),.5,0), ((1,1,1,5),.7,8)])
        self.assertEqual((det.status,det.items,scored), ('error',(),()))
        self.assertIn('类别8',det.error_message)

    def test_equal_score_order_and_original_class_score_are_preserved(self):
        raw = [((0,0,0,5),.8,0), ((0,0,3,5),.8,0), ((4,1,9,1),.8,0)]
        det, scored = self.detect(raw)
        self.assertEqual(det.items, (scored[1],))
        self.assertEqual([p.xyxy for p in scored], [r[0] for r in raw])
        self.assertIsInstance(scored[1], Detection)


class ScoringRunTests(unittest.TestCase):
    def test_single_forward_keeps_full_ranking_counts_empty_fp_and_excludes_zeros_from_tracker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights, image = root/'fixture.pt', root/'fixture.png'
            weights.write_bytes(b'geometry fixture')
            Image.fromarray(np.zeros((10,10,3), dtype=np.uint8)).save(image)
            gt = [dict(xyxy=(1,2,5,6), class_id='pedestrian', track_id=None)]
            rows = [dict(role='model_val', key=d, frame_id=d, domain=d, camera_side='road',
                         namespace=dict(source_id=d,sensor_id='cam',episode_id='example'), timestamp_s=0.,
                         image=str(image), image_sha256=research.sha256(image), gt=gt if d=='SPD' else [])
                    for d in ('SPD','CARLA')]
            cfg = dict(output_root=str(root), _config_sha256='fixture', classes=['pedestrian'],
                       gates={'minimum_recall_iou50':{'pedestrian':.5}}, evaluation=dict(
                           imgsz=1280, confidence_keep=.01, confidence_operating=.15, half=False,
                           iou_nms=.7, max_det=300, warmup_frames=1))
            model = MagicMock()
            spd = [((0,0,0,5),.99,0), ((1,2,5,6),.8,0), ((1,2,3,2),.15,0), ((4,4,4,4),.14,0)]
            carla = [((0,1,0,4),.7,0), ((0,5,0,5),.1,0)]
            model.predict.side_effect = [native_result(spd), native_result(spd), native_result(carla)]
            torch = MagicMock()
            torch.cuda.is_available.return_value = True
            torch.cuda.get_device_name.return_value = 'mechanism fixture'
            torch.cuda.max_memory_allocated.return_value = 0
            ultra = SimpleNamespace(YOLO=lambda _: model, __version__='fixture')
            tracker, audit = MagicMock(), MagicMock()
            tracker.track.return_value = ()
            audit.report.return_value = {}
            modules = {'torch':torch, 'ultralytics':ultra,
                       'ultralytics.utils.torch_utils':SimpleNamespace(get_flops=MagicMock())}
            folder = root/'run'
            with patch.dict(sys.modules,modules), patch.object(evaluation,'ByteTrack',return_value=tracker), \
                    patch.object(evaluation,'source_info',return_value={'protected_files':{}}), \
                    patch.object(evaluation,'load_index',return_value=(rows,{'index_sha256':'fixture'})), \
                    patch.object(evaluation,'overlay'), patch('occluactisafe.experiments.visual_fonts.prepare_font_cache'):
                result = evaluation.evaluate_one(cfg, dict(family='YOLO11n',end2end=False), weights,
                                                 'finetuned',17,folder,forward_audit=audit,retain_zero_area=True)
            self.assertEqual(model.predict.call_count, 3)
            self.assertEqual([c.args[0] for c in audit.begin.call_args_list], ['warmup','model_val','model_val'])
            self.assertEqual(audit.finish.call_count, 3)
            self.assertEqual([len(c.args[0].items) for c in tracker.track.call_args_list], [1,0])
            self.assertEqual(result['zero_area_policy']['count'], 5)
            self.assertEqual(result['zero_area_policy']['operating_false_positives'], 3)
            records = [json.loads(line) for line in (folder/'逐帧预测跟踪与计时.jsonl').read_text(encoding='utf8').splitlines()]
            for frame, raw, indices in zip(records, (spd,carla), ([0,2,3],[0,1])):
                self.assertEqual(frame['detections'], [dict(xyxy=list(x), score=s, class_id='pedestrian') for x,s,_ in raw])
                self.assertEqual(frame['zero_area_prediction_indices'], indices)
                self.assertEqual(frame['status'],'ok')
                self.assertGreaterEqual(frame['detector_ms'],0.)
            self.assertEqual(records[1]['tracking_input_status'], 'empty')
            operating = result['domains']['SPD']
            self.assertEqual((operating['tp'],operating['fp'],operating['fn']), (1,2,0))
            self.assertEqual(operating['ap50_by_class']['pedestrian'], .5)
            empty = result['domains']['CARLA']
            self.assertEqual((empty['false_positives_in_negative_frames'],empty['negative_frames']), (1,1))
            self.assertIsNone(empty['map50_95'])

    def test_explicit_retry_preserves_original_files_and_rejects_another_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'dev'
            first = root/'seed_17'
            first.mkdir(parents=True)
            cfg = {'_config_sha256':'conf','dataset_snapshot':{'index_sha256':'idx'},'evaluation':{'imgsz':1280}}
            weight = root/'fixture.pt'
            weight.write_bytes(b'weight')
            digest = research.sha256(weight)
            state = dict(status='failed',seed=17,weight_sha256=digest,config_sha256='conf',data_index_sha256='idx',
                         error="ValueError('检测框面积必须为正')",forward_budget=dict(
                             observed_forward_starts={'warmup':20,'model_val':2135},pending_phase='model_val'))
            research.write_json(first/'评测状态.json',state)
            research.write_json(root/'seed_17_前向计数.json',state['forward_budget'])
            raw = first/'逐帧预测跟踪与计时.jsonl'
            raw.write_text('{}\n',encoding='utf8')
            initial = {p:research.sha256(p) for p in (*first.iterdir(),root/'seed_17_前向计数.json')}
            self.assertEqual(research.arm_directory(root,'seed_17'),first)
            with self.assertRaisesRegex(ValueError,'不能自动重放'):
                research.evaluate_arm(root,cfg,{},'seed_17',weight,digest,2876)
            with self.assertRaisesRegex(ValueError,'身份不符'):
                research.authorize_zero_area_retry(root,'seed_17','wrong_weight',cfg)
            research.authorize_zero_area_retry(root,'seed_17',digest,cfg)
            fixed = research.arm_directory(root,'seed_17')
            self.assertNotEqual(first,fixed)
            with patch.object(research,'evaluate_one',side_effect=RuntimeError('second failure')) as run:
                with self.assertRaisesRegex(RuntimeError,'second failure'):
                    research.evaluate_arm(root,cfg,{},'seed_17',weight,digest,2876)
            self.assertEqual(run.call_args.args[-1],fixed)
            self.assertTrue(run.call_args.kwargs['retain_zero_area'])
            self.assertNotEqual(run.call_args.kwargs['forward_audit'].state_path,root/'seed_17_前向计数.json')
            fixed.mkdir()
            with self.assertRaisesRegex(ValueError,'不能自动重放'):
                research.evaluate_arm(root,cfg,{},'seed_17',weight,digest,2876)
            self.assertEqual(initial, {p:research.sha256(p) for p in initial})
            self.assertFalse((root/'seed_17_封存.json').exists())


if __name__ == '__main__':
    unittest.main()
