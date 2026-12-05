"""N17 路口研究评测的分组、判定和一次性确认机制测试。"""
import copy
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from occluactisafe.experiments import detector_research_evaluation as ev


def measured(ap):
    counts = dict(tp=50, fp=50, fn=50, gt=100)
    latency = {'detector_ms':{'p95':100.}}
    spd = dict(by_class={k:dict(counts) for k in ev.PRIMARY}, ap50_by_class=dict(zip(ev.PRIMARY, ap)), latency=latency)
    carla = dict(negative_frames=60, false_positives_in_negative_frames=6, latency=latency)
    return dict(status='completed', errors=[], split='model_val', data_index_sha256='same',
                config_sha256='same', domains={'SPD':spd,'CARLA':carla}, carla_empty_frame_fp=.1)


class ResearchGateTest(unittest.TestCase):
    def setUp(self):
        self.baseline = measured((.4,.5,.6))
        self.candidate = measured((.5,.5,.6))

    def test_inclusive_boundaries_and_strict_improvement(self):
        self.assertTrue(ev.research_gate(self.candidate,self.baseline)['eligible'])
        self.assertFalse(ev.research_gate(self.baseline,self.baseline)['eligible'])
        self.candidate['domains']['SPD']['ap50_by_class']['pedestrian'] = .49
        self.assertFalse(ev.research_gate(self.candidate,self.baseline)['eligible'])

    def test_zero_gt_low_precision_and_low_recall(self):
        for counts in (dict(gt=0,tp=0,fp=0,fn=0), dict(gt=100,tp=49,fp=0,fn=51),
                       dict(gt=100,tp=100,fp=101,fn=0)):
            self.candidate['domains']['SPD']['by_class']['pedestrian'] = counts
            self.assertFalse(ev.research_gate(self.candidate,self.baseline)['eligible'])

    def test_latency_and_empty_frame_errors(self):
        self.candidate['domains']['CARLA']['latency']['detector_ms']['p95'] = 100.01
        self.assertFalse(ev.research_gate(self.candidate,self.baseline)['eligible'])
        self.candidate['domains']['CARLA']['latency']['detector_ms']['p95'] = 100.
        self.candidate['domains']['CARLA']['false_positives_in_negative_frames'] = 7
        self.candidate['carla_empty_frame_fp'] = 7/60
        self.assertFalse(ev.research_gate(self.candidate,self.baseline)['eligible'])
        self.candidate['domains']['CARLA']['negative_frames'] = 0
        with self.assertRaises(ValueError):
            ev.research_gate(self.candidate,self.baseline)

    def test_mismatched_frames_or_nan_is_error(self):
        self.candidate['data_index_sha256'] = 'different'
        with self.assertRaises(ValueError):
            ev.research_gate(self.candidate,self.baseline)
        self.candidate['data_index_sha256'] = 'same'
        self.candidate['domains']['SPD']['ap50_by_class']['vehicle'] = math.nan
        with self.assertRaises(ValueError):
            ev.research_gate(self.candidate,self.baseline)

    def test_missing_class_and_only_false_positives_are_distinct(self):
        candidate = self.candidate['domains']['SPD']
        ref = self.baseline['domains']['SPD']
        del candidate['by_class']['pedestrian']
        del candidate['ap50_by_class']['pedestrian']
        ref['by_class']['pedestrian'] = dict(gt=0,tp=0,fp=7,fn=0)
        ref['ap50_by_class']['pedestrian'] = None
        gate = ev.research_gate(self.candidate,self.baseline)
        self.assertFalse(gate['eligible'])
        self.assertEqual(gate['spd_class_counts']['pedestrian'],dict(gt=0,tp=0,fp=0,fn=0))
        self.assertEqual(gate['spd'],dict(macro_ap50=None,pedestrian_ap50=None))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            results = {'official': self.baseline, 'seed_17': self.candidate}
            for name, data in results.items():
                ev.write_json(folder/name/'验证指标.json',data)
            ev.draw_research_scores(folder, results)
            with (folder/'专项分类准入原值.csv').open(encoding='utf-8-sig',newline='') as stream:
                rows = [r for r in csv.DictReader(stream) if r['类别']=='pedestrian']
            self.assertEqual([(r['GT'],r['FP'],r['召回率'],r['精确率'],r['AP50']) for r in rows],
                             [('0','7','','0.0',''),('0','0','','','')])
            self.assertTrue((folder/'专项三类精度对照.png').is_file())

    def test_known_positives_without_predictions_have_zero_ap_and_all_missed(self):
        self.candidate['domains']['SPD']['by_class']['pedestrian'] = dict(gt=8,tp=0,fp=0,fn=8)
        self.candidate['domains']['SPD']['ap50_by_class']['pedestrian'] = 0.
        result = ev.research_gate(self.candidate, self.baseline)
        self.assertFalse(result['eligible'])
        self.assertEqual(result['spd']['pedestrian_ap50'],0.)
        self.assertEqual(result['spd_class_counts']['pedestrian']['fn'],8)

    def test_absent_class_v1_three_seed_gate_rejects_with_denominator_unknown(self):
        runs = [dict(candidate_id=f'm{s}', family='m', stage='finetuned', seed=s, status='completed',
                     spd_recall={'vehicle':.99,'cyclist':.97,'pedestrian':None},
                     carla_empty_frame_fp=0.,detector_p95_ms=1.,parameter_count=1) for s in ev.SEEDS]
        candidates = ev.family_candidates(runs, ev.SEEDS)
        self.assertIsNone(candidates[0]['spd_recall']['pedestrian'])
        self.assertIsNone(candidates[0]['macro_recall_mean'])
        self.assertIsNone(ev.select_detector(candidates,ev.load_config()['gates'])['selected_candidate'])

    def test_interruption_after_ticket_and_during_arm_does_not_restart_or_pass(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            ticket=d/'确认票据.json'
            release={'weights':{'seed_17':'fixed'}}
            ev.freeze(ticket,release)
            ev.freeze(ticket,release)
            with self.assertRaises(ValueError):
                ev.freeze(ticket,{'weights':{'seed_17':'replacement'}})
            weight=d/'weight.pt'
            weight.write_bytes(b'fixture')
            (d/'seed_17').mkdir()
            with patch.object(ev,'evaluate_one',side_effect=AssertionError('不得重新评分')):
                with self.assertRaisesRegex(ValueError,'不能自动重放'):
                    ev.evaluate_arm(d,{}, {},'seed_17',weight,ev.sha256(weight),2)
            self.assertFalse((d/'阶段结果.json').exists())

    def test_baseline_only_emits_no_decision_or_confirmation(self):
        from contextlib import ExitStack
        with TemporaryDirectory() as temp, ExitStack() as stack:
            node = Path(temp)
            study = node/'02_运行产物'/ev.STUDY/'round01_yolo11n/evaluation'
            before = node/'02_运行产物'/ev.RUN/'冻结数据元信息/逐帧数据索引.jsonl'
            before.parent.mkdir(parents=True)
            before.write_bytes(b'x')
            paths = [node/'split.json', node/'confirmation.json', node/'yolo11n.pt']
            for p in paths:
                p.write_bytes(b'{}')
            args = SimpleNamespace(phase='dev', baseline_only=True, probe_seed=None, weights=None,
                model='YOLO11n', study=study, split=paths[0], confirmation=paths[1],official=paths[2])
            for k,v in dict(ROOT=node,INDEX=ev.sha256(before),PARTITION_SHA=ev.sha256(paths[0]),
                            CONFIRMATION_SHA=ev.sha256(paths[1]),ASSETS={'yolo11n.pt':ev.sha256(paths[2])}).items():
                stack.enter_context(patch.object(ev,k,v))
            stack.enter_context(patch.object(ev,'evaluation_rows',return_value=[{'domain':'SPD'}]))
            stack.enter_context(patch.object(ev,'weight_identity',side_effect=AssertionError('不可访问训练权重')))
            baseline = stack.enter_context(patch.object(ev,'evaluate_arm',return_value={}))
            self.assertEqual(ev.run(args),study/'dev/official/验证指标.json')
            self.assertEqual(baseline.call_args.args[3],'official')
            self.assertFalse((study/'dev/阶段结果.json').exists())
            self.assertFalse((node/'03_验收证据'/ev.STUDY/'路口一次确认冻结.json').exists())

    def test_single_seed_probe_cannot_unlock_confirmation(self):
        h = {f'seed_{i}': str(i) for i in ev.SEEDS}
        state = dict(phase='dev', eligible=True, weights=h, split_sha256='s', confirmation_sha256='h',
                     official_sha256='o', model='m', decisions={k:{'eligible':True} for k in h})
        ev.promote(state,h,'s','h','o','m')
        for k, value in [('eligible',False), ('weights',{'seed_17':'17'}), ('decisions',{'seed_17':{'eligible':True}}),
                         ('model','other'), ('confirmation_sha256','different')]:
            wrong=copy.deepcopy(state)
            wrong[k] = value
            with self.assertRaises(ValueError):
                ev.promote(wrong,h,'s','h','o','m')

    def test_holdout_is_complete_and_dev_episodes_cannot_be_split(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'index.jsonl'
            rows = []
            def add(key,domain,role,episode):
                rows.append(dict(key=key, domain=domain, role=role, namespace={'episode_id':episode}))
            for i in range(5462):
                add('hold'+str(i),'SPD','train','yizhuang10-00')
            for i in range(300):
                add('carla'+str(i),'CARLA','model_val','neg')
            for k in ('dev1','dev2'):
                add(k,'SPD','train','yizhuang09-01')
            add('fit','SPD','train','yizhuang09-02')
            p.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf8')
            split = {'train_keys':['fit'],'dev_keys':['dev1','dev2']}
            hold = {'confirm_keys':['hold'+str(i) for i in range(5462)]}
            self.assertEqual(len(ev.evaluation_rows(p,split,hold,'dev')),302)
            self.assertEqual(len(ev.evaluation_rows(p,split,hold,'confirm')),5762)
            with self.assertRaises(ValueError):
                ev.evaluation_rows(p,{**split,'dev_keys':['dev1']},hold,'dev')
            with self.assertRaises(ValueError):
                ev.evaluation_rows(p,split,{'confirm_keys':hold['confirm_keys'][:-1]},'confirm')
            with self.assertRaises(ValueError):
                ev.evaluation_rows(p,{**split,'train_keys':['hold0']},hold,'dev')


if __name__ == '__main__':
    unittest.main()
