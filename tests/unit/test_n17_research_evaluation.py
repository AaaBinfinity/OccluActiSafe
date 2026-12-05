"""N17 路口研究评测的分组、判定和一次性确认机制测试。"""
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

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
