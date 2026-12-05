from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from occluactisafe.evaluation.detection_metrics import GroundTruthObject
from occluactisafe.experiments.detector_site_scoring import (
    PRIMARY, SCOPES, SEEDS, frame_counts, score_arm, score_stage, score_study)
from occluactisafe.perception.types import Detection, ZeroAreaPrediction


class SiteScoringTests(unittest.TestCase):
    def fixture(self):
        key='s0'
        gt=[GroundTruthObject((0,0,98,50),'pedestrian','p')]
        rows=[dict(key=key,width=200,height=200,gt=[asdict(g) for g in gt],domain='SPD',
                   namespace={'episode_id':'road-1'},camera_side='vehicle-side')]
        detections=[Detection((0,0,96,50),.25,'pedestrian'),ZeroAreaPrediction((40,0,40,32),.50,'pedestrian'),
                    Detection((0,0,32,17),.2499,'cyclist')]
        predictions=[dict(key=key,domain='SPD',status='ok',error=None,detector_ms=99.,detections=[asdict(d) for d in detections])]
        for i in range(300):
            rows.append(dict(key=str(i),gt=[] if i<60 else [asdict(gt[0])],width=200,height=200,domain='CARLA'))
            predictions.append(dict(key=str(i),domain='CARLA',status='empty',error=None,detector_ms=100.,detections=[]))
        metrics=dict(status='completed',errors=[],split='model_val',actual_frames=301,expected_frames=301,
                     carla_empty_frame_fp=0.,family='YOLOv8x',seed=17,stage='finetuned',
                     weight_sha256='candidate',data_index_sha256='dev',config_sha256='config',
                     domains=dict(SPD=dict(frames=1,latency={'detector_ms':{'p95':99.}},
                                  by_class={'pedestrian':dict(gt=1,tp=1,fp=1,fn=0)}),
                                  CARLA=dict(frames=300,negative_frames=60,false_positives_in_negative_frames=0,
                                             latency={'detector_ms':{'p95':100.}})))
        return rows,predictions,metrics

    def score(self,rows,predictions,metrics):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'预测.jsonl'
            path.write_text(''.join(json.dumps(p)+'\n' for p in predictions),encoding='utf8')
            return score_arm(rows,path,metrics)

    def test_cross_boundary_matching_zero_area_and_null_denominators(self):
        arm=self.score(*self.fixture())
        self.assertEqual(arm['summary']['scopes']['>96']['pedestrian']['tp'],1)
        self.assertEqual(arm['summary']['bands']['(32,96]']['pedestrian']['fp'],0)
        self.assertEqual(arm['summary']['bands']['<=32']['pedestrian']['fp'],1)
        self.assertEqual(arm['summary']['scopes']['ALL']['pedestrian']['precision'],.5)
        self.assertIsNone(arm['summary']['scopes']['ALL']['cyclist']['precision'])
        self.assertIsNone(arm['by_site_camera']['road']['infrastructure-side']['scopes']['>96']['vehicle']['recall'])
        self.assertEqual(arm['by_camera']['vehicle-side']['frames'],1)
        self.assertEqual(arm['by_site']['road'],arm['summary'])
        self.assertEqual(arm['detector_p95_ms'],{'SPD':99.,'CARLA':100.})

    def test_exact_32_and_96_edges_false_positive_uses_predicted_box(self):
        gt=[GroundTruthObject((0,10,32,20),'vehicle',None),GroundTruthObject((0,30,96,50),'vehicle',None)]
        pred=[Detection((0,70,97,90),.8,'vehicle'),Detection((0,0,35,7),.8,'cyclist')]
        c=frame_counts(gt,pred)
        self.assertEqual([c['vehicle',b,'fn'] for b in ('<=32','(32,96]','>96')],[1,1,0])
        self.assertEqual(c['vehicle','>96','fp'],1)
        self.assertEqual(c['cyclist','(32,96]','fp'],1)

    def test_refuses_mismatched_summary_or_missing_duplicate_frames(self):
        rows,preds,metrics=self.fixture()
        for wrong in (preds[:-1],preds[:-1]+[preds[0]]):
            with self.assertRaises(ValueError):
                self.score(rows,wrong,metrics)
        changed=deepcopy(metrics)
        changed['domains']['SPD']['latency']['detector_ms']['p95']=100.01
        with self.assertRaisesRegex(ValueError,'p95'):
            self.score(rows,preds,changed)
        changed=deepcopy(metrics)
        changed['domains']['SPD']['by_class']['pedestrian']['tp']=0
        with self.assertRaises(ValueError):
            self.score(rows,preds,changed)

    def arms(self):
        def score_row(tp,fp,fn):
            return dict(gt=tp+fn,pred=tp+fp,tp=tp,fp=fp,fn=fn)
        def arm(seed):
            return dict(seed=seed,model='YOLOv8x',stage='pretrained' if seed is None else 'finetuned',
                        weight_sha256=str(seed),data_index_sha256='dev',config_sha256='config',
                        sample_size={'SPD':500,'CARLA':300},confidence=.25,iou=.5,
                        detector_p95_ms={'SPD':100,'CARLA':100},carla_negative_frames=60,carla_negative_fp=6,
                        summary={'scopes':{s:{c:score_row(5,5 if seed else 6,5) for c in PRIMARY} for s in SCOPES}})
        return arm(None),{s:arm(s) for s in SEEDS}

    def test_all_seeds_exact_half_allowed_strict_macro_and_pedestrian_baseline(self):
        official,arms=self.arms()
        all_pass=score_stage('dev',official,arms)
        self.assertTrue(all(all_pass['scopes'][s]['eligible'] for s in SCOPES))
        # 宏F1正好相同不通过，一项失败不能被其他种子平均。
        arms[29]['summary']['scopes']['ALL']=deepcopy(official['summary']['scopes']['ALL'])
        first=score_stage('dev',official,arms)
        self.assertFalse(first['scopes']['ALL']['eligible'])
        self.assertTrue(first['scopes']['>32']['eligible'])
        # 三类宏改善、单独行人F1退化，也必须失败。
        official['summary']['scopes']['>96']['pedestrian'].update(tp=6,fp=5,fn=4,pred=11)
        for cls in ('vehicle','cyclist'):
            arms[17]['summary']['scopes']['>96'][cls].update(tp=10,fp=0,fn=0,pred=10)
        decision=score_stage('dev',official,arms)['scopes']['>96']['decisions']['seed_17']
        self.assertIn('行人F1低于官方基线或无法估计',decision['reasons'])
        self.assertGreater(decision['macro_f1'],decision['official_macro_f1'])

    def test_common_negative_and_latency_gates_apply_to_all_scopes(self):
        official,arms=self.arms()
        arms[43]['carla_negative_fp']=7
        arms[29]['detector_p95_ms']['SPD']=100.001
        phase=score_stage('confirm',official,arms)
        self.assertFalse(any(v['eligible'] for v in phase['scopes'].values()))
        for v in phase['scopes'].values():
            self.assertIn('每个CARLA负帧的误报超过0.10',v['decisions']['seed_43']['reasons'])
            self.assertIn('检测p95超过100毫秒',v['decisions']['seed_29']['reasons'])

    def test_no_substitution_between_phases_domains_or_weight_identities(self):
        official,arms=self.arms()
        dev=score_stage('dev',official,arms)
        hold=deepcopy(dev)
        hold.update(phase='confirm',data_index_sha256='hold')
        hold['scopes']['ALL']['eligible']=False
        dev['scopes']['>32']['eligible']=False
        study=score_study(dev,hold)
        self.assertEqual(study['widest_qualified_scope'],'>96')
        hold['weights']['seed_29']='other'
        with self.assertRaisesRegex(ValueError,'权重'):
            score_study(dev,hold)
        arms[29]['model']='YOLO11n'
        with self.assertRaisesRegex(ValueError,'架构'):
            score_stage('dev',official,arms)
